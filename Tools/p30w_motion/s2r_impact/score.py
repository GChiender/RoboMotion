"""Index-independent event metrics and comparisons for clocked simulation."""
import numpy as np

def episodes(zone,permit,blocked):
    n=len(zone)
    if len(permit)*40!=n or len(blocked)*40!=n:raise ValueError('clock')
    permit=np.repeat(permit,40).astype(bool)
    blocked=np.repeat(blocked,40).astype(bool)
    edges=np.diff(np.r_[0,np.asarray(zone,dtype=int),0])
    return [dict(start=.5*int(i),end=.5*int(j),overlap=.5*int(permit[i:j].sum()),
              missed=int(not blocked[i:j].any()))
            for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True)]

def check_trace(t,position,record):
    k=t//20
    return t>=20 and t%20==0 and position.shape==(10401,7) and np.array_equal(
        position[::40],record[k-1:k+260,:7])
