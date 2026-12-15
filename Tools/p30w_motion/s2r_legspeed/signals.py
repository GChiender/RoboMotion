"""Causal driver-side sample holds and velocity readout. Units are SI."""
import numpy as np
def need(v,name):
    if not v:raise ValueError(name)
def repeated(a):
    need(a.ndim==3 and a.shape[1:]==(12,3) and len(a)>0 and np.isfinite(a).all(),'leg channels')
    return np.r_[False,(a[:-1]==a[1:]).all(axis=(1,2))]
def phase(a):
    need(a.ndim==1 and len(a) and a.dtype==bool,'flags')
    start=np.flatnonzero(a[1:]&~a[:-1])+1
    end=np.flatnonzero(~a[1:]&a[:-1])+1
    complete=[i for i in start if i+3 in end and a[i:i+3].all()]
    if len(complete)<2 or (complete[-1]-complete[-2])%256:return None
    return int(complete[-1])
def indices(n,anchor):
    if anchor is None:return n.copy()
    need(np.min(n)>=anchor,'history')
    age=(n-anchor)%256
    return np.where(age<3,n-age-1,n)
def lowpass(a,tau,dt):
    need(dt>0 and a.ndim==2 and tau.shape==(a.shape[1],) and np.all(tau>=0)
        and np.isfinite(a).all() and np.isfinite(tau).all() and len(a),'filter')
    k=np.zeros_like(tau,dtype=float)
    k[tau>0]=np.exp(-dt/tau[tau>0])
    y=a.astype(float)
    for i in range(1,len(y)):
        y[i]+=k*(y[i-1]-y[i])
    return y
def tau_fit(t,q,v,missing):
    need(q.shape==v.shape and q.ndim==2 and len(q)==len(t)>10 and missing.shape==t.shape
        and missing.dtype==bool and np.isfinite(q).all() and np.isfinite(v).all(),'data')
    dt=np.diff(t)*1e-9
    need(np.min(dt)>0 and np.max(dt)<=.004,'clock')
    bad=np.r_[0,np.cumsum(missing)]
    ok=(bad[11:]-bad[:-11])==0
    area=np.cumsum(np.vstack([np.zeros(q.shape[1]),dt[:,None]*(v[:-1]+v[1:])*.5]),axis=0)
    b=q-area
    x=(v[10:]-v[:-10])[ok];y=(b[10:]-b[:-10])[ok]
    energy=(x*x).sum(axis=0)
    need(len(x)>10 and (energy>1.e-9).all(),'unobservable')
    return (x*y).sum(axis=0)/energy
