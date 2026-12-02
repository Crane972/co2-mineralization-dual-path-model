"""Recompute the WG versus WCG paired comparison using four integration sets."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from model import original, sobol_pool
from simulate import metrics
from fast_integration import fast_infer


def run(context, output):
    path = output/f"paired_refined_{context}.csv"
    source = output/f"p1_context{context}.npz"
    with np.load(source) as data:
        o,y = data["test_o"],data["test_y"]
    width,contrast = original.CONTEXTS[context]
    values = []
    for rep in range(4):
        pool = sobol_pool(15,61160000+1000*context+rep,width)
        prediction,_ = fast_infer(pool,o,[4,5],contrast,workers=2)
        values.append(prediction)
        print(f"Paired precision {context=} {rep=}",flush=True)
    predictions = np.stack(values)
    np.savez_compressed(output/f"paired_refined_{context}.npz",predictions=predictions,truth=y)
    v = np.stack([metrics(p,y) for p in predictions])
    paired = v[:,:,0,0]-v[:,:,1,0]
    means = paired.mean(1)
    se = means.std(ddof=1)/2
    central = paired.mean(0)
    rng = np.random.default_rng(61160900+context)
    bootstrap = central[rng.integers(0,len(y),(1000,len(y)))].mean(axis=1)
    lo,hi = np.quantile(bootstrap,[.025,.975])
    row = dict(context=context,n=len(y),mae_wg=v[:,:,0,0].mean(),mae_wcg=v[:,:,1,0].mean(),
               delta=means.mean(),integration_se=se,test_lo=lo,test_hi=hi,
               coverage_wg=v[:,:,0,1].mean(),coverage_wcg=v[:,:,1,1].mean(),
               over_wg=v[:,:,0,2].mean(),over_wcg=v[:,:,1,2].mean(),
               resolved=2*se<=.00005 and (lo>0 or hi<0))
    pd.DataFrame([row]).to_csv(path,index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    for context in (0, 2, 4):
        if not (args.run_dir/f"p1_context{context}.npz").is_file():
            parser.error(f"Missing context {context} baseline. Run simulate.py first.")
    for context in (0, 2, 4):
        run(context, args.run_dir)
