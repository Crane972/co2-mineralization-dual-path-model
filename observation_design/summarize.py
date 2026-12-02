"""Separate design repetition, held-out uncertainty and quadrature sensitivity."""
from simulate import *
import itertools

METRICS = ["mae","coverage","over","bias","width"]
TAUS = [.07,.04]
BUDGETS = [3.,6.,9.]


def named(x):
    return dict(zip(METRICS,map(float,x)))


def numeric_flags(p):
    delta = abs(p[0]-p[1])
    return (delta[:,:,0]>.0006)|(delta[:,:,1]>.003)|(delta[:,:,2]>.003)


def row_selection(values,cost,tau,budget):
    valid = (values[:,0]<=tau)&(values[:,1]>=.85)&(values[:,2]<=.10)&(cost<=budget)
    ids = np.flatnonzero(valid)
    return int(min(ids,key=lambda m:(cost[m],values[m,0],m))) if len(ids) else -1


def p1_summary(context,data):
    locked = np.load(OUT/f"p1_locked_context{context}.npy")
    d,dy,t,ty = (data[k] for k in ("design_p","design_y","test_p","test_y"))
    detail, test_rows, deltas, boots, boundary, design_rows = [],[],[],[],[],[]
    for e,est in enumerate((0,3)):
        a,b = [metrics(p,ty,est) for p in t]
        bounds_all = bounds(a,.05/(6*16*3))
        bounds_one = bounds(a,.05)
        for m in MASKS:
            test_rows.append(dict(context=context,est=est,mask=m,n=len(a),cost=COST[m],
                    **named(a.mean(axis=0)[m]),mae_up=bounds_all[m,0],coverage_lo=bounds_all[m,1],
                    over_up=bounds_all[m,2],mae_up_single=bounds_one[m,0],
                    coverage_lo_single=bounds_one[m,1],over_up_single=bounds_one[m,2],
                    flagged_fraction=numeric_flags(t)[:,m].mean(),
                    pool_mae_delta=b[:,m,0].mean()-a[:,m,0].mean(),
                    pool_coverage_delta=b[:,m,1].mean()-a[:,m,1].mean(),
                    pool_over_delta=b[:,m,2].mean()-a[:,m,2].mean()))
        for rep,r,j,k in itertools.product(range(10),range(2),range(2),range(3)):
            first, second = locked[rep,:,e,r,j,k]
            record = dict(context=context,est=est,repeat=rep,rule=r,tau=TAUS[j],budget=BUDGETS[k],
                          mask=first,mask_replica=second,agreed=first==second)
            if first>=0:
                m = first
                record.update(cost=COST[m],**named(a.mean(axis=0)[m]),
                              heldout_point_pass=bool(a[:,m,0].mean()<=TAUS[j] and
                                                     a[:,m,1].mean()>=.85 and a[:,m,2].mean()<=.10),
                              heldout_bound_pass=bool(bounds_all[m,0]<=TAUS[j] and
                                                      bounds_all[m,1]>=.85 and bounds_all[m,2]<=.10),
                              heldout_point_replica=bool(b[:,m,0].mean()<=TAUS[j] and
                                                     b[:,m,1].mean()>=.85 and b[:,m,2].mean()<=.10))
                record["numerical_undecided"] = bool(first!=second or
                    record["heldout_point_pass"]!=record["heldout_point_replica"])
            else:
                record["numerical_undecided"] = bool(first!=second)
            detail.append(record)
    a,b = [metrics(p,ty) for p in t]
    rng = np.random.default_rng(61140000+context)
    for lhs,rhs in [(4,5),(0,4),(0,1),(0,5)]:
        diff = a[:,lhs,0]-a[:,rhs,0]
        boot = diff[rng.integers(0,len(diff),(1000,len(diff)))].mean(axis=1)
        lo,hi = np.quantile(boot,[.025,.975])
        deltas.append(dict(context=context,lhs=lhs,rhs=rhs,n=len(diff),mean=diff.mean(),
                           lo=lo,hi=hi,pool_replica=(b[:,lhs,0]-b[:,rhs,0]).mean(),
                           cost_delta=COST[rhs]-COST[lhs]))
    for rep in range(10):
        val = metrics(d[rep,0],dy[rep])[:,:,:3]
        val2 = metrics(d[rep,1],dy[rep])[:,:,:3]
        mu, mu2 = val.mean(0),val2.mean(0)
        for mask in MASKS:
            design_rows.append(dict(context=context,repeat=rep,mask=mask,cost=COST[mask],
                mae=mu[mask,0],coverage=mu[mask,1],over=mu[mask,2],mae_margin=.04-mu[mask,0],
                coverage_margin=mu[mask,1]-.85,over_margin=.10-mu[mask,2],
                numerical_warning=numeric_flags(d[rep])[:,mask].mean()))
        weights = rng.multinomial(len(val),np.full(len(val),1/len(val)),size=1000)/len(val)
        averages = (weights @ val.reshape(len(val),-1)).reshape(1000,16,3)
        for tau,budget in itertools.product(TAUS,BUDGETS):
            out = [row_selection(v,COST,tau,budget) for v in averages]
            for mask,count in zip(*np.unique(out,return_counts=True)):
                boots.append(dict(context=context,repeat=rep,tau=tau,budget=budget,mask=mask,count=count))
        for tau,ratio in itertools.product(np.linspace(.03,.07,41),np.geomspace(.25,4,33)):
            cost = np.array([original.cost(m,[3*ratio,2,3,5]) for m in MASKS])
            m0 = row_selection(mu,cost,tau,np.inf)
            m1 = row_selection(mu2,cost,tau,np.inf)
            boundary.append(dict(context=context,repeat=rep,tau=tau,ratio=ratio,mask=m0,replica=m1))
    return detail,test_rows,deltas,boots,boundary,design_rows


def p2_summary(context,data,base):
    rows,config = [],[]
    truth = data["truth"]
    rng = np.random.default_rng(61150000+context)
    ids = rng.integers(0,len(truth),(1000,len(truth)))
    for name in ["base","kp_narrow","kp_wide","background_wide","native_wide"]:
        pred = data[name]
        prior = data[name+"_prior"]
        for estimator in (0,3):
            plain = np.broadcast_to(prior[0],(len(truth),1,4))
            prior_metrics = metrics(plain,truth,estimator)[:,0]
            prior_replica = metrics(np.broadcast_to(prior[1],plain.shape),truth,estimator)[:,0]
            observed = metrics(pred[0],truth,estimator)
            secondary = metrics(pred[1],truth,estimator)
            for mask,measures,other in [(-1,prior_metrics,prior_replica)]+[
                (int(m),observed[:,k],secondary[:,k]) for k,m in enumerate(data["masks"])]:
                baseline = prior_metrics if mask in (-1,0) else observed[:,0]
                diff = baseline[:,0]-measures[:,0]
                lo,hi = np.quantile(diff[ids].mean(axis=1),[.025,.975])
                rows.append(dict(context=context,prior=name,est=estimator,mask=mask,
                                 **named(measures.mean(0)),mae_replica=other[:,0].mean(),
                                 gain=diff.mean(),gain_lo=lo,gain_hi=hi,
                                 prior_q05=prior[0,1],prior_q95=prior[0,2],prior_median=prior[0,3]))
            dp = data[name+"_design"]
            y = base["design_y"][0]
            for tau,budget in itertools.product(TAUS,BUDGETS):
                config.append(dict(context=context,prior=name,est=estimator,tau=tau,budget=budget,
                    mask=select(metrics(dp[0],y,estimator),tau,budget),
                    replica=select(metrics(dp[1],y,estimator),tau,budget)))
    return rows,config


def p3_summary():
    rows,policies = [],[]
    for stage in ["screen","confirm"]:
        for path in sorted(OUT.glob(f"p3_{stage}_*.npz")):
            _,_,context,scenario = path.stem.split("_",3)
            with np.load(path) as data:
                p,y = data["p"],data["truth"]
                v,v1 = [metrics(x,y) for x in p]
                band = bounds(v,.05)
                central = v.mean(0)
                for k,m in enumerate(data["masks"]):
                    rows.append(dict(context=int(context),scenario=scenario,stage=stage,
                        mask=m,n=len(y),**named(central[k]),mae_up=band[k,0],
                        coverage_lo=band[k,1],over_up=band[k,2],
                        numeric_warning=numeric_flags(p)[:,k].mean(),
                        coverage_replica=v1[:,k,1].mean()))
                for j,(tau,budget) in enumerate(itertools.product(TAUS,BUDGETS)):
                    for method in ["locked","adapted"]:
                        m = data[method][j]
                        r = dict(context=int(context),scenario=scenario,stage=stage,method=method,
                                 tau=tau,budget=budget,mask=int(m),n=len(y))
                        if m>=0:
                            k = np.flatnonzero(data["masks"]==m)[0]
                            r.update(**named(central[k]),mae_up=band[k,0],coverage_lo=band[k,1],
                                     over_up=band[k,2],
                                     numeric_warning=numeric_flags(p)[:,k].mean(),
                                     point_pass=bool(central[k,0]<=tau and central[k,1]>=.85 and central[k,2]<=.1))
                        policies.append(r)
    return rows,policies


def write(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    OUT = parser.parse_args().run_dir
    if not any(OUT.glob("p1_context?.npz")):
        parser.error("No baseline checkpoints found. Run simulate.py first.")
    p1_total = [[] for _ in range(6)]
    p2_total = [[],[]]
    for c in range(6):
        path = OUT/f"p1_context{c}.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            for total,rows in zip(p1_total,p1_summary(c,data)):
                total.extend(rows)
            path2 = OUT/f"p2_context{c}.npz"
            if path2.exists():
                with np.load(path2) as p2:
                    for total,rows in zip(p2_total,p2_summary(c,p2,data)):
                        total.extend(rows)
        print("Summarized",c,flush=True)
    names = ["selection_runs","test_metrics","paired_mae","bootstrap_selection",
             "configuration_boundaries","new_design_margins"]
    for rows,name in zip(p1_total,names):
        write(rows,name)
    write([r for r in p1_total[0] if r["numerical_undecided"]],"numerical_undecided")
    for rows,name in zip(p2_total,["prior_and_estimator","prior_design_selection"]):
        write(rows,name)
    for rows,name in zip(p3_summary(),["stress_metrics","stress_policies"]):
        write(rows,name)
