"""Reuse the seven component likelihoods across all sixteen configurations."""
from integration import *
import math


@njit(cache=True,fastmath=True,nogil=True)
def fast_block(y,z,obs,masks,contrast):
    n = len(z)
    nm = len(masks)
    result = np.empty((len(obs),nm,6))
    flags = np.zeros((len(obs),nm))
    any_t,any_g,any_b,any_c,any_b_only,any_cb = False,False,False,False,False,False
    for m in masks:
        any_t |= bool(m&2)
        any_g |= bool(m&4)
        any_b |= bool(m&8)
        any_c |= bool(m&1 and not m&8)
        any_b_only |= bool(m&8 and not m&1)
        any_cb |= bool(m&9==9)
    logs = np.empty(n)
    weights = np.empty((nm,n))
    for row in range(len(obs)):
        o = obs[row]
        largest = -np.inf
        for i in range(n):
            logs[i] = gaussian_w(y[i],o,0)
            largest = max(largest,logs[i])
        total = np.zeros(nm)
        first = np.zeros(nm)
        second = np.zeros(nm)
        square = np.zeros(nm)
        skipped = 0
        for i in range(n):
            base = logs[i]-largest
            if base < -42.:
                skipped += 1
                for k in range(nm):
                    weights[k,i] = 0.
                continue
            p = y[i]
            w = math.exp(base)
            t = math.exp(gaussian_w(p,o,6)) if any_t else 1.
            g = math.exp(-.5*((p[12]-o[12])**2/.0625+(p[13]-o[13])**2/.0225+
                (p[14]-o[14])**2/.0025)) if any_g else 1.
            b = math.exp(-.5*((p[15]-o[15])**2+(p[16]-o[16])**2+(p[17]-o[17])**2)/.0144) if any_b else 1.
            ic = math.exp(isotope_loglike(p,o,True,False,contrast)) if any_c else 1.
            ib = math.exp(isotope_loglike(p,o,False,True,contrast)) if any_b_only else 1.
            icb = math.exp(isotope_loglike(p,o,True,True,contrast)) if any_cb else 1.
            v = z[i]
            for k in range(nm):
                m = masks[k]
                a = w
                if m&2:
                    a *= t
                if m&4:
                    a *= g
                if m&8:
                    a *= b*(icb if m&1 else ib)
                elif m&1:
                    a *= ic
                weights[k,i] = a
                total[k] += a
                first[k] += a*v
                second[k] += a*v*v
                square[k] += a*a
        for k in range(nm):
            if total[k]<1e-120 or skipped*math.exp(-42.)>1e-7*total[k]:
                for i in range(n):
                    logs[i] = loglike(y[i],o,masks[k],contrast)
                result[row,k],_ = stats(logs,z,np.arange(n),n,logs.max())
                continue
            s = total[k]
            mu = first[k]/s
            q05,q50,q95 = z[0],z[0],z[-1]
            cumulative = 0.
            for i in range(n):
                cumulative += weights[k,i]
                if cumulative<.05*s and i+1<n:
                    q05 = z[i+1]
                if cumulative<.5*s and i+1<n:
                    q50 = z[i+1]
                if cumulative>=.95*s:
                    q95 = z[i]
                    break
            result[row,k,0] = mu
            result[row,k,1] = q05
            result[row,k,2] = q95
            result[row,k,3] = q50
            result[row,k,4] = second[k]/s-mu*mu
            result[row,k,5] = s*s/square[k]
            flags[row,k] = skipped*math.exp(-42.)/s
    return result,flags


def fast_infer(pool,obs,masks,contrast,workers=3):
    masks = np.asarray(masks,dtype=np.int64)
    if workers==1:
        return fast_block(*pool,obs,masks,contrast)
    fast_block(*pool,obs[:0],masks,contrast)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(fast_block,*pool,chunk,masks,contrast)
                for chunk in np.array_split(obs,workers)]
        outputs = [job.result() for job in jobs]
    return tuple(np.concatenate([r[k] for r in outputs]) for k in range(2))
