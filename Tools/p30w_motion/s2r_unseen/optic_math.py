"""All rotations are body-frame angular increments, in degrees."""
import numpy as np
from scipy.spatial.transform import Rotation

GRID=np.arange(-20,41)

def rotation(t,w,a,b,split=1):
    """Time-order body rates, interpolating *rates* at both partial endpoints."""
    dt=np.diff(t)
    if (t.ndim!=1 or len(t)<3 or w.shape!=(len(t),3) or a.shape!=b.shape or
        a.ndim!=1 or np.any((dt<=0)|(dt>6)) or not np.isfinite(w).all()
        or not np.isfinite(t).all() or np.any(~np.isfinite(a+b)|(a>=b)|(a<t[0])|(b>t[-1]))):
        raise ValueError('clock or rate')
    if split>1:
        h=np.r_[(t[:-1,None]+dt[:,None]*np.arange(split)/split).ravel(), t[-1]]
        w=np.column_stack([np.interp(h,t,x) for x in w.T])
        t=h
        dt=np.diff(t)
    dr=Rotation.from_rotvec((w[1:]+w[:-1])*(.0005*dt[:,None])).as_matrix()
    prefix=np.empty((len(t),3,3))
    prefix[0]=np.eye(3)
    for i,r in enumerate(dr):
        prefix[i+1]=prefix[i]@r
    def query(x):
        i=t.searchsorted(x,'right')-1
        i=np.minimum(i,len(dt)-1)
        h=(x-t[i])[:,None]
        inc=(w[i]+.5*(w[i+1]-w[i])*h/dt[i,None])*h*.001
        return prefix[i]@Rotation.from_rotvec(inc).as_matrix()
    return Rotation.from_matrix(query(a).transpose(0,2,1)@query(b)).as_rotvec(degrees=True)

def estimate(dist,blocks,robust="cauchy"):
    """Robust loss on angular differences. Keep complete blocks including both cameras."""
    keys,codes=np.unique(blocks,return_inverse=True)
    n=len(keys)
    if (n==0 or dist.shape!=(len(blocks),len(GRID)) or not np.isfinite(dist).all()
            or np.any(dist<0) or codes.ndim!=1):
        raise ValueError('distances or blocks')
    loss=dist**2
    if robust=="cauchy":
        loss=.30**2*np.log1p(loss/.30**2)
    elif robust=="huber":
        loss-=np.maximum(dist-.30,0)**2
    elif robust!="square":raise ValueError("loss")
    table=np.zeros((n,len(GRID)))
    np.add.at(table,codes,loss)
    total=table.sum(axis=0)
    identifiable=np.ptp(total)>1.e-10
    lag=int(GRID[total.argmin()]) if identifiable else None
    lo=hi=None
    if n>=4 and identifiable:
        draws=np.random.default_rng(219).integers(n,size=(2000,n))
        costs=table[draws].sum(axis=1)
        estimable=np.ptp(costs,axis=1)>1.e-10
        if estimable.all():
            lo,hi=map(int,np.percentile(GRID[costs.argmin(axis=1)],[2.5,97.5],method='nearest'))
    return dict(lag=lag,blocks=n,lo=lo,hi=hi,
                raw=float(np.sqrt(np.mean(dist[:,20]**2))),
                fixed=float(np.sqrt(np.mean(dist[:,31]**2))),
                p95=float(np.percentile(dist[:,31],95)),
                fitted=float(np.sqrt(np.mean(dist[:,lag+20]**2))) if identifiable else None)

def geodesic(observed,ref):
    """Distances between rotations, not distances between rotation vectors."""
    m=Rotation.from_rotvec(observed,degrees=True).as_matrix()
    r=Rotation.from_rotvec(ref.reshape(-1,3),degrees=True).as_matrix().reshape(len(m),-1,3,3)
    err=m[:,None].swapaxes(2,3)@r
    return np.degrees(Rotation.from_matrix(err.reshape(-1,3,3)).magnitude()).reshape(len(m),-1)

def supported(t,q,a,b,limit):
    from scipy.spatial.transform import Slerp
    out=np.full((len(a),3),np.nan)
    valid=(a>=t[0])&(b<=t[-1])&(b>a)
    if np.any(np.diff(t)<=0) or np.any(abs(np.linalg.norm(q,axis=1)-1)>.01):raise ValueError("chronology")
    gaps=np.r_[0,np.cumsum(np.diff(t)>limit)]
    lo=np.clip(t.searchsorted(a,"right")-1,0,len(t)-1)
    hi=np.clip(t.searchsorted(b),0,len(t)-1)
    valid&=gaps[lo]==gaps[hi]
    sl=Slerp((t-t[0])*1e-6,Rotation.from_quat(q))
    out[valid]=(sl((a[valid]-t[0])*1.e-6).inv()*sl((b[valid]-t[0])*1.e-6)).as_rotvec(degrees=True)
    return out
