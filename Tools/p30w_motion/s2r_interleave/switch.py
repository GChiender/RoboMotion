"""Kinematic diagnostics only. Quaternions in XYZW order, body-frame gyro."""
import numpy as np

def yaw_rate(q,gyro):
    q=np.asarray(q,dtype=float)
    gyro=np.asarray(gyro,dtype=float)
    if q.ndim!=2 or q.shape[1]!=4 or gyro.shape!=(len(q),3) or not np.isfinite(q).all() or not np.isfinite(gyro).all():
        raise ValueError('attitude data')
    size=np.linalg.norm(q,axis=1)
    if (size<1e-7).any():
        raise ValueError('zero quaternion')
    x,y,z,w=(q/size[:,None]).T
    sine=2*(w*x+y*z)
    cosine=1-2*(x*x+y*y)
    d=sine*sine+cosine*cosine
    if (d<.01).any():raise ValueError('pitch singular')
    return (sine*gyro[:,1]+cosine*gyro[:,2])/d

def sides(w):
    if w.ndim!=2 or w.shape[1]!=4: raise ValueError("4 wheels required")
    l=(w[:,0]+w[:,2])*0.5
    r=(w[:,1]+w[:,3])*0.5
    return np.c_[l,r,r-l]

def steps(t,rate):
    if t.ndim!=1 or t.shape!=rate.shape or not len(t) or t.dtype!=np.int64 or (np.diff(t)<=0).any() or not np.isfinite(rate).all():raise ValueError("time or rate")
    return np.r_[0.,np.diff(t)*(rate[1:]+rate[:-1])*0.5e-9]

def phases(origin,horizon,pulses,delay=500_000_000):
    out=[]
    if not len(pulses) or delay<=0:raise ValueError('incomplete protocol')
    def add(i,stage,l,h):
        if h>l:out.append((i,stage,l,h))
    add(-1,'before',origin,pulses[0][0])
    prev=origin
    for i,(l,h) in enumerate(pulses):
        bound=pulses[i+1][0] if i+1<len(pulses) else horizon
        if not prev<=l<h<=bound:raise ValueError('overlap or inversion')
        cut=min(l+2_000_000_000,h)
        rest=min(bound,h+delay)
        add(i,'first',l,cut)
        add(i,'sustain',cut,h)
        add(i,'brake',h,rest)
        add(i,'idle',rest,bound)
        prev=h
    return out

def settled(u):
    if u.ndim!=3 or u.shape[1:]!=(4,6) or not len(u) or not np.isfinite(u).all():raise ValueError('invalid MIT')
    mask=(u[:,:,1]==0).all(axis=1)&(u[:,:,4]==5).all(axis=1)
    if not mask[-1]:raise ValueError('no zero target hold')
    a=np.flatnonzero(~mask)
    return int(a[-1]+1) if len(a) else 0
