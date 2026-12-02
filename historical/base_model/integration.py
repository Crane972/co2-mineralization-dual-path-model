from model import np, njit

@njit(cache=True)
def gaussian_w(y, o, start):
    s, q = 0., 0.
    for j in range(start,start+6):
        r = y[j]-o[j]
        s += r
        q += r*r
    return -.5*(q-.0004/(.0025+6*.0004)*s*s)/.0025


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


