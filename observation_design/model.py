"""Compiled implementation of the archived analytic reduced model."""
from pathlib import Path
import os
import math

HERE = Path(__file__).resolve().parent
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from numba import njit
from scipy.special import ndtri
from scipy.stats import qmc
import experiment as original

TIMES = original.TIMES


@njit(cache=True)
def integral(rate, time):
    x = rate * time
    if abs(x) < 1e-7:
        return time * (1 + x / 2 + x * x / 6)
    return np.expm1(x) / rate


@njit(cache=True)
def features(parameter, variant=0, weight=.9, kd=.03):
    volume, kp, cb, old = parameter
    fractions = np.array([.5, .5]) if variant == 0 else np.array([.35, .35, .3])
    flow = np.array([.8, .2]) if variant == 0 else np.array([.65, .25, .1])
    sampling = np.array([weight, 1-weight]) if variant == 0 else np.array([.8, .18, .02])
    multiplier = np.ones(2) if variant == 0 else np.array([.7, 1.1, 1.6])
    y = np.zeros(27)
    z, net = 0., -old
    for j in range(len(flow)):
        q = flow[j]
        v = fractions[j] * volume
        rate, k = q / v, kp * multiplier[j]
        a, sm = -rate-k, rate+k+kd
        gap = np.sqrt(sm*sm-4*rate*kd)
        l1, l2 = (-sm+gap)/2, (-sm-gap)/2
        h1, h2, g = (a-l2)/gap, (l1-a)/gap, k/gap
        a0, r0 = cb*v, old*fractions[j]
        for i in range(6):
            t = TIMES[i]
            on, after = min(t,1.), max(t-1,0.)
            p1, p2 = integral(l1,on)*np.exp(l1*after), integral(l2,on)*np.exp(l2*after)
            ai, pi = q*(h1*p1+h2*p2), q*g*(p1-p2)
            decay = np.exp(-.12*t)
            u1 = a0*np.exp(l1*t)+cb*q*integral(l1,t)+.12*r0*decay*integral(l1+.12,t)
            u2 = a0*np.exp(l2*t)+cb*q*integral(l2,t)+.12*r0*decay*integral(l2+.12,t)
            ab, pb = h1*u1+h2*u2, g*(u1-u2)
            y[i] += (ai+ab)*sampling[j]/v
            y[i+6] += q*integral(-rate,on)*np.exp(-rate*after)*sampling[j]/v
            y[i+18] += ai*sampling[j]/v
            if i == 2 or i == 4 or i == 5:
                b = 0 if i == 2 else i-3
                ei = q*on-ai-pi
                eb = a0+r0+cb*q*t-ab-pb-r0*decay
                y[15+b] += ei+eb
                y[24+b] += ei
            if i == 5:
                z += pi
                net += pi+pb+r0*decay
    y[12], y[13], y[14] = np.log(volume), old, cb
    y[18:24] /= y[:6]
    y[24:27] /= y[15:18]
    return y, z, net


@njit(cache=True, nogil=True)
def batch_features(parameters, variant=0, weight=.9, kd=.03):
    obs, targets = np.empty((len(parameters),27)), np.empty((len(parameters),2))
    for i in range(len(parameters)):
        obs[i], targets[i,0], targets[i,1] = features(parameters[i],variant,weight,kd)
    return obs, targets


def pack(obs):
    return np.ascontiguousarray(np.column_stack([
        obs["W"],obs["T"],obs["G"],obs["B"][:,::2],obs["C"][:,:6],
        obs["B"][:,1::2],obs["C"][:,-2:]]))


def generate(parameters, noise_seed, variant=0, weight=.9, kd=.03, drift=0.):
    raw, truth = batch_features(np.ascontiguousarray(parameters[:,:4]),variant,weight,kd)
    db, di = parameters[:,4:6].T
    isotope = db[:,None]+(di-db)[:,None]*raw[:,18:27]
    isotope[:,:6] += drift*(1-np.exp(-TIMES))/(1-np.exp(-3.))
    boundary = np.stack((raw[:,15:18],isotope[:,6:]),axis=-1).reshape(-1,6)
    means = dict(W=raw[:,:6],C=np.column_stack((isotope[:,:6],db,di)),
                 T=raw[:,6:12],G=raw[:,12:15],B=boundary)
    return pack(original.observe(means,noise_seed)), truth


@njit(cache=True)
def equicorrelated(residual, independent, shared):
    return (np.dot(residual,residual)-shared/(independent+len(residual)*shared)*residual.sum()**2)/independent


@njit(cache=True)
def isotope_loglike(y, obs, c, b, contrast):
    if not (c or b):
        return 0.
    ma, mb, va, vb = -8., -8.-contrast, 1., .16
    if c:
        ma += (obs[27]+8.)/1.16
        mb += .5*(obs[28]+8.+contrast)
        va, vb = .16/1.16, .08
    aa, ab, bb, ra, rb, rr = 0.,0.,0.,0.,0.,0.
    if c:
        sa,sb,sr = 0.,0.,0.
        for k in range(18,24):
            f = y[k]
            r = obs[k]-(1-f)*ma-f*mb
            a = 1-f
            aa+=a*a/.64
            ab+=a*f/.64
            bb+=f*f/.64
            ra+=a*r/.64
            rb+=f*r/.64
            rr+=r*r/.64
            sa+=a
            sb+=f
            sr+=r
        scale=.0625/(.64*(.64+6*.0625))
        aa-=scale*sa*sa
        ab-=scale*sa*sb
        bb-=scale*sb*sb
        ra-=scale*sa*sr
        rb-=scale*sb*sr
        rr-=scale*sr*sr
    if b:
        for k in range(24,27):
            f = y[k]
            a = 1-f
            r = obs[k]-a*ma-f*mb
            aa+=a*a
            ab+=a*f
            bb+=f*f
            ra+=a*r
            rb+=f*r
            rr+=r*r
    m00,m11=aa+1/va,bb+1/vb
    det=m00*m11-ab*ab
    return -.5*(rr-(m11*ra*ra-2*ab*ra*rb+m00*rb*rb)/det+np.log(det*va*vb))


@njit(cache=True)
def loglike(y, obs, mask, contrast):
    value = -.5*equicorrelated(y[:6]-obs[:6],.0025,.0004)
    if mask & 2:
        value -= .5*equicorrelated(y[6:12]-obs[6:12],.0025,.0004)
    if mask & 4:
        value -= .5*((y[12]-obs[12])**2/.0625+(y[13]-obs[13])**2/.0225+
                     (y[14]-obs[14])**2/.0025)
    if mask & 8:
        r = y[15:18]-obs[15:18]
        value -= .5*np.dot(r,r)/.0144
    return value+isotope_loglike(y,obs,mask&1,mask&8,contrast)


@njit(cache=True)
def physical(u, width):
    v = min(max(np.exp(width*u[0]),.2),6.)
    kp = min(max(.8*np.exp(.65*u[1]),.08),3.)
    from_zero = .7071067811865475
    return np.array([v,kp,.05+.275*(1+math.erf(u[2]*from_zero)),
                     .4*(1+math.erf(u[3]*from_zero))])


def sobol_pool(power, seed, width, kp_sd=.65, cb=(.05,.6), old=(0.,.8)):
    u = qmc.Sobol(4,scramble=True,seed=seed).random_base2(power)
    p = np.column_stack((np.clip(np.exp(width*ndtri(u[:,0])),.2,6),
                         np.clip(.8*np.exp(kp_sd*ndtri(u[:,1])),.08,3),
                         cb[0]+(cb[1]-cb[0])*u[:,2],
                         old[0]+(old[1]-old[0])*u[:,3]))
    y,z = batch_features(p)
    order = np.argsort(z[:,0])
    return y[order], z[order,0]
