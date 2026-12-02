"""Check WC marginal likelihood against direct 6 x 6 normal densities. Constants cancel in weights."""
from run_weight import *
p,w=prior(26111831)
ix=np.arange(0,len(p),1024)
dic,f,z=response(p[ix],w[ix])
out,y=generate(192,20,.70,26111802,26111812,26111822)
c=out['C'][:10]
got=iso_ll(c,20,isotope_terms(f))
diffs=[]
for j in range(len(c)):
    ma=-8+(c[j,-2]+8)/1.16
    mb=-28+(.5*(c[j,-1]+28))
    expected=[]
    for v in f:
        cov=COV_C+(.16/1.16)*np.outer(1-v,1-v)+.08*np.outer(v,v)
        r=c[j,:6]-(1-v)*ma-v*mb
        expected.append(-.5*(r@np.linalg.solve(cov,r)+np.linalg.slogdet(cov)[1]))
    diffs.append(np.max(np.abs((got[j]-got[j,0])-(expected-expected[0]))))
print('maximum absolute discrepancy in log likelihood differences',max(diffs), 'over',len(c)*len(ix),'direct fits')
assert max(diffs)<1e-9
