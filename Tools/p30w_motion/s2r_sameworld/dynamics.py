"""Floor contact hypotheses. R and W are in metres."""
import numpy as np
R=.108
W=.0225
def tangent(z,c):
    a=np.asarray(z,dtype=float)
    if (a.ndim!=1 or not a.size or not np.isfinite(a).all() or np.max(np.abs(a))>=1
        or not np.isfinite(c) or not 0<=c<W):
        raise ValueError('invalid wheel envelope')
    b=np.sqrt(1-a*a)
    return (R-c)+c*b,(W-c)+c*np.abs(a)
from contextlib import contextmanager

@contextmanager
def footprint(m,ids,radius,width):
    if (ids.shape!=(4,) or ids.dtype.kind not in 'iu' or ids.min()<1 or ids.max()>=len(m.geom_size)
        or len(set(ids))!=4 or radius.shape!=width.shape or radius.shape!=(4,)
        or not np.all((radius>0)&(radius<=R+1e-14)&(width>0)&(width<=W+1e-14))):
        raise ValueError('wheel dimensions')
    old=m.geom_size[ids].copy()
    if not np.all(old==[R,W,0.]):raise ValueError('source changed')
    try:
        m.geom_size[ids,0]=radius
        m.geom_size[ids,1]=width
        yield
    finally:
        m.geom_size[ids]=old
