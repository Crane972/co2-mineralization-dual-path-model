"""Generate independent paired systems and preserve posterior predictions."""
from integration import *
from fast_integration import fast_infer
import argparse
import time
import pandas as pd
from scipy.stats import norm

OUT = Path("runs/observation_design")
MASKS = np.arange(16)
COST = np.array([original.cost(mask) for mask in MASKS])
P2_MASKS = np.array([0,4,1,5])
PRESSURES = {
    "three_path": dict(variant=1),
    "weight_070": dict(weight=.7), "weight_098": dict(weight=.98),
    "drift_m04": dict(drift=-.4), "drift_p04": dict(drift=.4),
    "drift_m08": dict(drift=-.8), "drift_p08": dict(drift=.8),
    "kd_half": dict(kd=.015), "kd_double": dict(kd=.06),
}
GROUPS = [list(PRESSURES)[:1],list(PRESSURES)[1:3],list(PRESSURES)[3:7],list(PRESSURES)[7:]]


def get_predictions(pools, obs, masks, contrast):
    outputs = [fast_infer(pool,obs,masks,contrast) for pool in pools]
    return np.stack([r[0] for r in outputs]), max(float(r[1].max()) for r in outputs)


def metrics(prediction, truth, estimator=0):
    err = prediction[:,:,estimator]-truth[:,None]
    return np.stack((abs(err),((prediction[:,:,1]<=truth[:,None])&
             (prediction[:,:,2]>=truth[:,None])),err>.1,err,
             prediction[:,:,2]-prediction[:,:,1]),axis=-1)


def wilson(p, n, quantile):
    a = quantile**2/n
    center = (p+a/2)/(1+a)
    radius = quantile*np.sqrt(p*(1-p)/n+a/(4*n))/(1+a)
    return center-radius,center+radius


def bounds(values, alpha):
    n = len(values)
    mean = values.mean(axis=0)
    quantile = norm.isf(alpha)
    cov_lo,_ = wilson(mean[:,1],n,quantile)
    _,over_hi = wilson(mean[:,2],n,quantile)
    return np.column_stack((mean[:,0]+quantile*values[:,:,0].std(axis=0,ddof=1)/np.sqrt(n),
                           cov_lo,over_hi))


def select(values, tau, budget, conservative=False, cost=COST):
    central = values.mean(axis=0)
    applied = bounds(values,.05/48) if conservative else central[:,:3]
    valid = (applied[:,0]<=tau)&(applied[:,1]>=.85)&(applied[:,2]<=.10)&(cost<=budget)
    ids = np.flatnonzero(valid)
    return int(min(ids,key=lambda i:(cost[i],central[i,0],i))) if len(ids) else -1


def pools_for(context,power=14,base=61110000,**prior):
    width,_ = original.CONTEXTS[context]
    return [sobol_pool(power,base+1000*context+i,width,**prior) for i in range(2)]


def p1(context,pools):
    path = OUT/f"p1_context{context}.npz"
    if path.exists():
        return np.load(path)
    width,contrast = original.CONTEXTS[context]
    seed = 61110000+1000*context
    design_o, design_y, design_p, dropped = [],[],[],[]
    for rep in range(10):
        checkpoint = OUT/f"p1_context{context}_design{rep}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                o,y,pred,bound = (saved[key] for key in ("o","y","p","bound"))
        else:
            p = original.sample(384,seed+100+2*rep,width,contrast)
            o,y = generate(p,seed+101+2*rep)
            pred,bound = get_predictions(pools,o,MASKS,contrast)
            np.savez_compressed(checkpoint,o=o,y=y,p=pred,bound=bound)
        design_o.append(o)
        design_y.append(y[:,0])
        design_p.append(pred)
        dropped.append(bound)
        print(f"P1 context {context} design {rep+1}/10",flush=True)
    locked = np.empty((10,2,2,2,2,3),dtype=int)
    for rep,(p,y) in enumerate(zip(design_p,design_y)):
        for q in range(2):
            for k,est in enumerate((0,3)):
                values = metrics(p[q],y,est)
                for r,rule in enumerate((False,True)):
                    for t,tau in enumerate((.07,.04)):
                        locked[rep,q,k,r,t] = [select(values,tau,b,rule) for b in (3.,6.,9.)]
    np.save(OUT/f"p1_locked_context{context}.npy",locked)
    p = original.sample(2000,seed+500,width,contrast)
    o,y = generate(p,seed+501)
    pred,bound = get_predictions(pools,o,MASKS,contrast)
    np.savez_compressed(path,design_o=design_o,design_y=design_y,design_p=design_p,
                        test_o=o,test_y=y[:,0],test_p=pred,screened_mass=max(bound,*dropped))
    print(f"P1 context {context} 2000 independent tests",flush=True)
    return np.load(path)


def p2(context,pools,p1_data):
    path = OUT/f"p2_context{context}.npz"
    if path.exists():
        return
    _,contrast = original.CONTEXTS[context]
    obs, truth = p1_data["test_o"],p1_data["test_y"]
    priors = dict(kp_narrow=dict(kp_sd=.40),kp_wide=dict(kp_sd=.90),
                  background_wide=dict(cb=(.02,.8)),native_wide=dict(old=(0.,1.2)))
    results = {"base":p1_data["test_p"][:,:,P2_MASKS]}
    for name,prior in priors.items():
        alternative = pools_for(context,base=61120000,**prior)
        results[name],_ = get_predictions(alternative,obs,P2_MASKS,contrast)
        results[name+"_design"],_ = get_predictions(alternative,p1_data["design_o"][0],MASKS,contrast)
        results[name+"_prior"] = np.array([[z.mean(),*np.quantile(z,[.05,.95,.5])] for _,z in alternative])
    results["base_prior"] = np.array([[z.mean(),*np.quantile(z,[.05,.95,.5])] for _,z in pools])
    results["base_design"] = p1_data["design_p"][0]
    np.savez_compressed(path,truth=truth,masks=P2_MASKS,**results)
    print(f"P2 context {context} complete",flush=True)


def p3(context,pools,p1_data):
    width,contrast = original.CONTEXTS[context]
    ds,dy = p1_data["design_p"][:,0],p1_data["design_y"]
    dv = metrics(ds.reshape(-1,16,6),dy.ravel())
    locked = np.array([select(dv,tau,b) for tau in [.07,.04] for b in [3.,6.,9.]])
    compare = sorted(set([0,1,4,5,9,12,15]+[int(m) for m in locked if m>=0]))
    seed = 61130000+1000*context
    design = original.sample(256,seed+1,width,contrast)
    test = original.sample(256,seed+3,width,contrast)
    saved = {}
    for name,setting in {"base":{},**PRESSURES}.items():
        path = OUT/f"p3_screen_{context}_{name}.npz"
        if not path.exists():
            do,dy = generate(design,seed+2,**setting)
            dp,_ = get_predictions(pools,do,MASKS,contrast)
            adapted = np.array([select(metrics(dp[0],dy[:,0]),tau,b) for tau in [.07,.04] for b in [3.,6.,9.]])
            chosen = np.array(sorted(set(compare+[int(m) for m in adapted if m>=0])))
            o,y = generate(test,seed+4,**setting)
            pred,bound = get_predictions(pools,o,chosen,contrast)
            np.savez_compressed(path,truth=y[:,0],observation=o,dp=dp,dy=dy[:,0],p=pred,
                                masks=chosen,locked=locked,adapted=adapted,screened_mass=bound)
        with np.load(path) as data:
            saved[name] = {key:data[key] for key in ["truth","p","masks","locked","adapted"]}
        print(f"P3 context {context} screen {name}",flush=True)
    def coverage(name):
        data = saved[name]
        m = locked[-1] if locked[-1]>=0 else 0
        k = np.flatnonzero(data["masks"]==m)[0]
        return metrics(data["p"][0],data["truth"])[:,k,1].mean()
    worst = [min(group,key=coverage) for group in GROUPS]
    confirm = original.sample(1024,seed+5,width,contrast)
    for name in ["base",*worst]:
        path = OUT/f"p3_confirm_{context}_{name}.npz"
        if not path.exists():
            chosen = saved[name]["masks"]
            o,y = generate(confirm,seed+6,**PRESSURES.get(name,{}))
            pred,bound = get_predictions(pools,o,chosen,contrast)
            np.savez_compressed(path,truth=y[:,0],observation=o,p=pred,masks=chosen,
                                locked=locked,adapted=saved[name]["adapted"],screened_mass=bound)
        print(f"P3 context {context} confirm {name}",flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("all", "baseline", "p2", "p3"), default="all")
    parser.add_argument("--context", type=int, choices=range(6), action="append")
    args = parser.parse_args()
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    task = args.task
    contexts = args.context or range(6)
    for context in contexts:
        start = time.perf_counter()
        pools = pools_for(context)
        with p1(context,pools) as data:
            if task in ["all","p2"]:
                p2(context,pools,data)
            if task in ["all","p3"]:
                p3(context,pools,data)
        print(f"Finished {context=} {task=} in {time.perf_counter()-start:.1f}s",flush=True)


if __name__ == "__main__":
    main()
