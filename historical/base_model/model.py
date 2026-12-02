"""Analytic reduced-flow-path model for the archived reference inversion."""
import numpy as np
from numba import njit
TIMES = np.array([.25,.5,1.,1.5,2.,3.])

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


