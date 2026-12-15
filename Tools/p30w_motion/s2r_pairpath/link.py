"""Pair timing in a single clock at a time. Inputs are integer nanoseconds."""
import numpy as np

M=1_000_000


def require(ok,why):
    if not ok:
        raise ValueError(why)


def join(v,q,h,ppm=0):
    """From final dequeue to final JPEG. ppm allows faster host clock, conservative floor."""
    require(v.shape==q.shape==h.shape and v.ndim==2 and v.shape[1]==2 and
            all(a.dtype==np.int64 for a in (v,q,h)) and np.all(q>=v) and ppm>=0,'time axis')
    dq=q.max(1)[:,None]-q
    peer=h.max(1)[:,None]-h
    floor=np.maximum(0,np.floor(peer/(1+ppm/1e6)).astype(np.int64)-dq).max(1)
    return dict(board=q.max(1)-v.min(1),floor=floor,peer=peer.max(1),
                rx_delta=h[:,1]-h[:,0],switch=(q.argmax(1)!=h.argmax(1)))


def anchor(t,h,f,r):
    """Image age from the causal rolling 2-second IMU offset envelope. Retain negatives."""
    require(t.shape==h.shape and f.shape==r.shape and t.ndim==f.ndim==1 and
            all(a.dtype==np.int64 for a in (t,h,f,r)) and np.all(np.diff(t)>0)
            and np.all(np.diff(h)>=0),'telemetry')
    lo=np.searchsorted(t,f-2000*M)
    hi=np.minimum(np.searchsorted(t,f,side='right'),np.searchsorted(h,r,side='right'))
    valid=hi>lo
    count=np.maximum(hi-lo,0)
    lag=np.full(len(f),np.nan)
    age=lag.copy()
    diff=h-t
    base=np.fromiter((diff[a:b].min() for a,b in zip(lo[valid],hi[valid])),dtype=np.int64)
    age[valid]=f[valid]-t[hi[valid]-1]
    lag[valid]=(r[valid]-f[valid])-base
    return dict(valid=valid,count=count,age=age,lag=lag)


def history(q,h,ppm=0):
    """Stronger floor from previously completed camera messages in the past five board seconds."""
    require(q.ndim==2 and q.shape==h.shape and q.shape[1]==2 and
            all(x.dtype==np.int64 and np.all(np.diff(x,axis=0)>0) for x in (q,h))
            and 0<=ppm<=10_000,'history clock')
    latest=q.max(1)
    host=h.max(1)
    result=np.zeros(len(q),np.int64)
    for k in range(2):
        for i in range(0,len(q),4096):
            ids=np.arange(i,min(len(q),i+4096))
            before=np.searchsorted(q[:,k],latest[ids]-5000*M)
            top=int((ids-before+1).max())
            rr=ids[:,None]-np.arange(top)
            keep=rr>=before[:,None]
            rr=np.maximum(0,rr)
            dx=host[ids,None]-h[rr,k]
            dy=latest[ids,None]-q[rr,k]
            floor=dx*1_000_000//(1_000_000+ppm)-dy
            result[ids]=np.maximum(result[ids],np.where(keep,floor,0).max(1))
    return result
