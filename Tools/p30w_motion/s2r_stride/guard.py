"""Trigger times and weighted RMS. An edge refers to a controller event, not a sensor receipt."""
import numpy as np
def combined(n,r):
    weights=np.asarray(n)
    values=np.asarray(r,float)
    if (not weights.size or weights.shape!=values.shape or weights.ndim!=1 or not np.isfinite([weights,values]).all()
            or weights.min()<=0 or values.min()<0):raise ValueError('weights or errors')
    return float(np.average(values**2,weights=weights)**.5)
def edges(t,m):
    if (m.shape!=t.shape or m.ndim!=1 or m.size<2 or m[0] or m[-1] or not np.isin(m,[0,1]).all()
            or t.dtype.kind!='i' or np.any(np.diff(t)<=0)):raise ValueError('mode coverage')
    return t[1:][m[1:]!=m[:-1]]
