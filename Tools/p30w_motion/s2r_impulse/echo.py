"""Packet timing only. This observable combines two fields from the same packet."""
import numpy as np
MS=1_000_000

def detect(t,y,t0,threshold=.5):
    """Return status, relative nanoseconds (prior, first, confirm), plateau checks."""
    if (t.dtype!=np.int64 or y.ndim!=1 or t.shape!=y.shape or not len(y)
            or not np.isfinite(y).all() or not 0<threshold<1):
        raise ValueError('invalid values')
    dt=np.diff(t)
    if np.any((dt<=0)|(dt>4*MS)):
        raise ValueError('gap or reversal')
    a,b=t.searchsorted([t0,t0+10*MS])
    if a<3 or b==len(t):
        raise ValueError('support')
    old=bool(np.all(abs(y[a-3:a])<=.25))
    active=y>=threshold
    if active[a-1]:
        return 'preactive',None,None,None,old,False
    for j in range(a,b-1):
        if active[j] and active[j+1]:
            compatible=bool(old and np.all(abs(y[j:j+2]-1)<=.25))
            return ('seen',int(t[j-1]-t0),int(t[j]-t0),int(t[j+1]-t0),old,compatible)
    return 'missing',None,None,None,old,False

def readout(v,e,scale,u0,u1):
    if (v.shape!=e.shape or v.ndim!=1 or not np.isfinite([scale,u0,u1]).all()
            or scale<=0 or u0==u1 or not np.isfinite(v).all() or not np.isfinite(e).all()):
        raise ValueError('readout')
    return (e/scale+3*v-u0)/(u1-u0)
