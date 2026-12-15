"""Board-clock observations of isolated yaw commands."""
import numpy as np
from s2r_transfer.sessions import MS, require
from s2r_interleave.switch import yaw_rate, steps

def edges(t,c):
    require(len(t)>2 and np.all(np.diff(t)>0) and c.shape==(len(t),3)
            and np.isfinite(c).all() and not c[:,:2].any(),'clock or translation')
    active=c[:,2]!=0
    require(active.any() and not active[0] and not active[-1],'unbounded pulse')
    cuts=np.flatnonzero(np.diff(active))+1
    out=[]
    for i,j,b in zip(cuts[::2],cuts[1::2],[*cuts[2::2],len(t)]):
        require(np.all(c[i:j,2]*c[i,2]>0),'reversal')
        out.append((i,j,b))
    return out

def releases(u):
    require(len(u)>0 and u.shape[1:]==(16,7) and np.isfinite(u).all(),'MIT shape')
    v=u[:,3::4,1]
    held=(v==0)&(u[:,3::4,3]==0)&(u[:,3::4,4]==5)
    require(held[-1].all() and (v!=0).any(axis=0).all(),'unexercised or unbounded wheels')
    return [int(np.flatnonzero(~m)[-1])+1 for m in held.T]

def angles(t,x):
    require(x.shape==(len(t),10) and np.isfinite(x).all(),'IMU shape')
    q=x[:,6:]
    norm=np.linalg.norm(q,axis=1)
    require(np.max(abs(norm-1))<.02,'IMU quaternion')
    vx,vy,vz,w=(q/norm[:,None]).T
    yaw=np.unwrap(np.arctan2(2*(vx*vy+w*vz),1-2*(vy*vy+vz*vz)))
    rate=yaw_rate(q,x[:,3:6])
    return np.degrees(np.c_[np.cumsum(steps(t,rate)),yaw-yaw[0]])

def measure(t,a,left,right,stop):
    i,j=t.searchsorted([left,right])
    require(i<j<len(t) and t[j]<stop and left>=t[0] and t[i]-left<=10*MS
            and np.max(np.diff(t[i:j+1]))<=10*MS,'IMU gap or censoring')
    return i,j,a[j]-a[i]

def reverse(t,aligned):
    """First sustained reverse rate, retrospective after 20 ms of observations."""
    first=None
    for i,w in enumerate(aligned):
        if w>=-.03 or not np.isfinite(w):
            first=None
        elif first is None or t[i]-t[i-1]>10*MS:
            first=i
        elif t[i]-t[first]>=20*MS:
            return first
    return None
