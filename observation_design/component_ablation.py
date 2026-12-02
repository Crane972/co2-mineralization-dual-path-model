from pathlib import Path
import argparse
import json
from model import *
from integration import gaussian_w,stats
import pandas as pd
CODES=np.array([0,1,2,4,7,8,16,24,31],dtype=np.int64)
LABELS=['W','W+G_V','W+G_R0','W+G_cb','WG','W+B_mass','W+B_iso','WB','WGB']
@njit(cache=True,nogil=True)
def block(y,z,obs,contrast):
    answer=np.empty((len(obs),len(CODES),6));logs=np.empty(len(z))
    for j in range(len(obs)):
        o=obs[j];comp=np.empty((len(z),6))
        for i in range(len(z)):
            p=y[i]
            comp[i,0]=gaussian_w(p,o,0)
            comp[i,1]=-.5*(p[12]-o[12])**2/.0625
            comp[i,2]=-.5*(p[13]-o[13])**2/.0225
            comp[i,3]=-.5*(p[14]-o[14])**2/.0025
            comp[i,4]=-.5*np.sum((p[15:18]-o[15:18])**2)/.0144
            comp[i,5]=isotope_loglike(p,o,False,True,contrast)
        for k,code in enumerate(CODES):
            for i in range(len(z)):
                logs[i]=comp[i,0]
                for h in range(5):
                    if code&(1<<h):logs[i]+=comp[i,h+1]
            answer[j,k],_=stats(logs,z,np.arange(len(z)),len(z),logs.max())
    return answer
def main():
    parser = argparse.ArgumentParser(description="Compare individual observation components.")
    parser.add_argument("--run-dir", type=Path, required=True)
    output = parser.parse_args().run_dir
    for context in (2, 3):
        if not (output/f'p1_context{context}.npz').is_file():
            parser.error(f"Missing context {context} baseline. Run simulate.py first.")
    rows=[];paired=[]
    for ci in [2,3]:
        contrast=2. if ci==2 else 20.
        with np.load(output/f'p1_context{ci}.npz') as f:o=f['test_o'][:512];truth=f['test_y'][:512]
        preds=[]
        for pool in range(2):
            path=output/f'components_c{ci}_q{pool}.npz'
            if path.exists():p=np.load(path)['p']
            else:
                y,z=sobol_pool(14,61110000+1000*ci+pool,.5)
                p=block(y,z,o,contrast);np.savez_compressed(path,p=p,truth=truth,codes=CODES)
            preds.append(p)
            for k,label in enumerate(LABELS):
                e=p[:,k,0]-truth
                cov=(p[:,k,1]<=truth)&(p[:,k,2]>=truth)
                rows.append(dict(context=ci,pool=pool,package=label,n=512,mae=abs(e).mean(),bias=e.mean(),rmse=np.sqrt(np.mean(e**2)),coverage=cov.mean(),width=(p[:,k,2]-p[:,k,1]).mean(),over=(e>.1).mean()))
                delta=abs(p[:,0,0]-truth)-abs(e);se=delta.std(ddof=1)/np.sqrt(len(delta))
                paired.append(dict(context=ci,pool=pool,package=label,gain=delta.mean(),lo=delta.mean()-1.96*se,hi=delta.mean()+1.96*se))
            print('components',ci,pool,flush=True)
        check={'context':ci,'max_mean_difference':float(abs(preds[0][...,0]-preds[1][...,0]).max()),'n_mean_sensitive':int((abs(preds[0][...,0]-preds[1][...,0])>.002).sum()),'n_endpoint_sensitive':int((np.max(abs(preds[0][...,1:3]-preds[1][...,1:3]),axis=-1)>.005).sum())}
        (output/f'components_c{ci}_check.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    pd.DataFrame(rows).to_csv(output/'component_metrics.csv',index=False)
    pd.DataFrame(paired).to_csv(output/'component_paired.csv',index=False)
if __name__=='__main__':main()
