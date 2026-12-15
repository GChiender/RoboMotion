"""Causal history bounds and independent contact predictions for P30W."""
import numpy as np
from s2r_endtour.motion import MS, check

STEP = 500000
OFFSETS = (4, 8, 12, 16)

def plan(imu, joint, mit, seed):
    """Locate four past starts and count *completed* steps on each clock."""
    check(isinstance(seed,(int,np.integer)), 'seed')
    clocks = []
    for stamps, limit in ((imu,10),(joint,4),(mit,4)):
        check(stamps.ndim == 1 and stamps.dtype == np.int64, 'clock')
        t = stamps[stamps<=seed]
        check(len(t) and t[0]>0 and np.all(np.diff(t)>0) and seed-t[-1]<=limit*MS, 'clock order')
        clocks.append(t)
    i,j,k = clocks
    check(i[-1]==seed and len(i)>=17, 'require 17 past frames')
    earliest = i[-17]
    for t,limit,start in ((i,10,earliest),(j,4,earliest),(k,4,earliest-4*MS)):
        a = t.searchsorted(start,'right')-1
        check(a>=0 and 0<=start-t[a]<=limit*MS and np.all(np.diff(t[a:])<=limit*MS), 'history gap')
    rows = []
    for offset in OFFSETS:
        idx = len(i)-1-offset
        n = int((seed-i[idx])//STEP)
        check(n>0, 'zero steps')
        rows.append((idx,int(j.searchsorted(i[idx],'right')-1),n))
    return rows

def states(samples):
    check(samples.shape==(4,4) and np.isfinite(samples).all(), 'four terminal states')
    gap,vx,vy,vz = np.median(samples,axis=0)
    variants = dict(median=(gap,0.,0.,0.),heave=(gap,0.,0.,vz),moving=(gap,vx,vy,vz))
    for k,(depth,*_) in zip(OFFSETS,samples,strict=True):
        variants[f'single{5*k}'] = (depth,0.,0.,0.)
    return variants

def advance(q,v,delta):
    check(q.shape==v.shape==(16,) and np.isfinite([q,v]).all() and
          isinstance(delta,(int,np.integer)) and 0<=delta<=4*MS, 'feedback age')
    return q + (delta*1.e-9)*v

PHASES = ('base', *(f'warm{k*5}' for k in OFFSETS))

def representative(pairs):
    """Offline-only selection. Never select by measured yaw."""
    check(tuple(k for k,v in pairs)==PHASES and np.isfinite([v for k,v in pairs]).all(),
          'complete signed predictions')
    value = sorted(v for k,v in pairs)[2]
    return next(k for k,v in pairs if v==value)
