"""Infer effective report lag solely from pre-transition records. Never a hardware latency estimate."""
import numpy as np
from s2r_horizon.drive import delays

TICK=500_000
LAGS=np.arange(21,dtype=np.int64)
GAIN=np.repeat([1.,.5],[12,4])

def need(ok,msg):
    if not ok:raise ValueError(msg)


def report(u,q):
    x,v,ff,kp,kd,peak=np.moveaxis(u[...,:6],-1,0)
    force=ff+kp*(x-q[...,0])+kd*(v-q[...,1])
    return GAIN*np.clip(force,-peak,peak)


def fit(t,x,u,q,at):
    need(len(t)==len(q) and len(x)==len(u) and u.shape[1:2]==q.shape[1:2]==(16,),'rows')
    for stamp in (t,x):
        need(stamp.dtype.kind=='i' and len(stamp)>400 and stamp[-1]<at and stamp[0]<at-1_010_000_000,'causal')
        stamps=stamp[stamp>=at-1_010_000_000]
        gaps=np.diff(np.r_[stamps,at])
        need((gaps>0).all() and gaps.max()<=4_000_000,'gaps')
    active=t>=at-1_000_000_000
    q=q[active];t=t[active]
    err=[]
    for lag in LAGS:
        i=x.searchsorted(t-lag*TICK,'right')-1
        need((i>=0).all(),'support')
        err.append(np.mean((report(u[i],q)-q[:,:,2])**2,axis=0)**.5)
    err=np.asarray(err)
    need(np.isfinite(err).all(),'invalid')
    estimate=delays('full')
    for j,a in enumerate(err.T):
        best=np.flatnonzero(a==a.min())
        # A tied interval x_lag=i represents (i-1,i] ticks on this sampling grid.
        if len(best)<=7 and np.all(np.diff(best)==1) and best[-1]<20 and best[0]>0:
            estimate[j]=(int(best[0]+best[-1]))//2
    return estimate,err


def age(ns):
    need(0<ns<=10_000_000,'age')
    return max(1,(ns+TICK//2)//TICK)


def band(x):
    need(0<x<=200,'outside')
    return 'first' if x<=20 else 'early' if x<=80 else 'late'
