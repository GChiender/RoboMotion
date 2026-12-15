"""Causal observation assembly on a fixed MIT tick lattice."""
import numpy as np
MS=1_000_000
def require(ok,reason):
    if not ok:raise ValueError(reason)
def before(t,at,lag,gap,skip=0):
    require(t.ndim==at.ndim==1 and len(at)>0 and t.dtype.kind==at.dtype.kind=='i' and
        lag>=0 and gap>0 and skip>=0 and np.all(np.diff(at)>0) and np.all(np.diff(t)>0),'clock')
    k=t.searchsorted(at-lag)-1
    require(k[0]>=skip and np.all(at-lag-t[k]<=gap) and
            np.all(np.diff(t[k[0]-skip:k[-1]+1])<=gap),'history')
    return k-skip

def active(x):
    require(x.ndim==3 and x.shape[1:]==(16,6) and np.isfinite(x).all(),'policy order MIT')
    return np.any(np.diff(np.c_[x[:,:12,0],x[:,12:,1]],axis=0),axis=1)

def marks(tx,u,st,fire):
    require(len(tx)==len(u) and fire.shape==st.shape and fire[0] and
        np.all(np.diff(tx)>0) and np.all(np.diff(st)==10*MS),'clock')
    changes=np.flatnonzero(active(u))+1
    old=changes[tx[changes]<st[0]-3*MS]
    require(len(old)>=2 and old[-1]-old[-2]==10,'standing cadence')
    ix=old[-1]+10+np.arange(len(st))*5
    require(ix[-1]<len(tx) and abs(tx[ix]-st).max()<2*MS,'tick correspondence')
    actual=changes[(changes>=ix[0])&(changes<=ix[-1])]
    require(np.array_equal(actual,ix[fire]),'inference mismatch')
    return ix
def maskbits(mask):
    require(type(mask) is int and 0<=mask<32,'mask')
    return [bool(mask>>i & 1) for i in range(5)]
