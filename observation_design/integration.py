"""Posterior importance quadrature on independent scrambled Sobol pools."""
from model import *
from concurrent.futures import ThreadPoolExecutor


@njit(cache=True)
def gaussian_w(y, o, start):
    s, q = 0., 0.
    for j in range(start,start+6):
        r = y[j]-o[j]
        s += r
        q += r*r
    return -.5*(q-.0004/(.0025+6*.0004)*s*s)/.0025


@njit(cache=True)
def components(y, o, contrast, wanted):
    v = np.zeros(7)
    if wanted[2]:
        v[0] = gaussian_w(y,o,6)
    if wanted[4]:
        v[1] = -.5*((y[12]-o[12])**2/.0625+(y[13]-o[13])**2/.0225+(y[14]-o[14])**2/.0025)
    if wanted[8]:
        v[2] = -.5*((y[15]-o[15])**2+(y[16]-o[16])**2+(y[17]-o[17])**2)/.0144
    for k in range(1,4):
        if wanted[16+k]:
            v[2+k] = isotope_loglike(y,o,k&1,k&2,contrast)
    return v


@njit(cache=True)
def stats(logw, z, ids, count, maxlog):
    weights = np.empty(count)
    total, m, ms, sq = 0.,0.,0.,0.
    for i in range(count):
        w = np.exp(logw[i]-maxlog)
        weights[i] = w
        value = z[ids[i]]
        total += w
        m += w*value
        ms += w*value*value
        sq += w*w
    lo,med,hi,cum = z[ids[0]],z[ids[0]],z[ids[count-1]],0.
    for i in range(count):
        cum += weights[i]
        if cum < .05*total and i+1<count:
            lo = z[ids[i+1]]
        if cum < .5*total and i+1<count:
            med = z[ids[i+1]]
        if cum >= .95*total:
            hi = z[ids[i]]
            break
    mean = m/total
    return np.array([mean,lo,hi,med,ms/total-mean*mean,total*total/sq]), total


@njit(cache=True,nogil=True)
def integrate_block(y, z, observations, masks, contrast):
    out = np.empty((len(observations),len(masks),6))
    dropped = np.zeros((len(observations),len(masks)))
    wanted = np.zeros(20,np.bool_)
    for mask in masks:
        for bit in [2,4,8]:
            if mask&bit:
                wanted[bit] = True
        wanted[16+(mask&1)+(2 if mask&8 else 0)] = True
    n = len(z)
    for i in range(len(observations)):
        o = observations[i]
        w = np.empty(n)
        for j in range(n):
            w[j] = gaussian_w(y[j],o,0)
        cut = w.max()-25.
        ids = np.flatnonzero(w>=cut)
        matrix = np.empty((len(masks),len(ids)))
        for j in range(len(ids)):
            k = ids[j]
            v = components(y[k],o,contrast,wanted)
            for m in range(len(masks)):
                mask = masks[m]
                matrix[m,j] = w[k]+(v[0] if mask&2 else 0)+(v[1] if mask&4 else 0)+(
                    v[2] if mask&8 else 0)+v[2+(mask&1)+(2 if mask&8 else 0)]*(1 if mask&9 else 0)
        for m in range(len(masks)):
            logs = matrix[m]
            largest = logs.max()
            out[i,m],norm = stats(logs,z,ids,len(ids),largest)
            bound = (n-len(ids))*np.exp(min(700.,cut-largest))/norm
            if bound>1e-7:
                mask = masks[m]
                full = np.empty(n)
                full[ids] = logs
                for k in range(n):
                    if w[k]<cut:
                        full[k] = loglike(y[k],o,mask,contrast)
                out[i,m],_ = stats(full,z,np.arange(n),n,full.max())
            else:
                dropped[i,m] = bound
    return out,dropped


def infer(pool,obs,masks,contrast,workers=3):
    chunks = np.array_split(obs,workers)
    masks = np.asarray(masks,dtype=np.int64)
    if workers==1:
        return integrate_block(*pool,chunks[0],masks,contrast)
    # Compile once before starting threads.
    integrate_block(*pool,chunks[0][:0],masks,contrast)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(integrate_block,*pool,chunk,masks,contrast) for chunk in chunks]
        result = [job.result() for job in jobs]
    return tuple(np.concatenate([r[k] for r in result]) for k in range(2))
