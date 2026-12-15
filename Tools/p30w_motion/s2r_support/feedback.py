"""Clock guard and observation sources for the SR9 diagnostic, offline only."""
from itertools import product
import numpy as np
FIELDS='GBQVWA'
BASE=(4,10)
CANDIDATES=list(product((3,4,5),(10,13,16)))
FIT=('CL2','CL3','CR1','CR2','C184')
ERRORS=('leg','wheel','gyro','tilt_deg','yaw_deg')
def previous(t,tick,skip=0,reserve=0,limit=4_000_000):
    u=np.asarray(tick)
    if (t.ndim!=1 or len(t)==0 or t.dtype.kind!='i' or u.dtype.kind!='i' or
            np.any(np.diff(t)<=0) or min(skip,reserve)<0):
        raise ValueError('bad clock')
    j=t.searchsorted(u-reserve)-1-skip
    if np.any(j<0) or np.any(u-t[j]>limit):raise ValueError('stale or missing')
    return j

def combine(mask,live,log):
    if type(mask)!=int or not 0<=mask<64:raise ValueError('invalid sources')
    def field(i):
        return (log[i] if mask&(1<<i) else live[i]).copy()
    w,g,q,v=(field(i) for i in range(4))
    for i,x in ((2,q),(3,v)):x[12:]=(log if mask&16 else live)[i][12:]
    return w,g,q,v,log[4].copy() if mask&32 else None

def select(rows):
    by={key:(np.asarray(v),peak) for key,v,peak in rows}
    if (len(rows)!=len(by) or BASE not in by or any(k not in CANDIDATES or x.shape!=(5,) or
        not np.isfinite([*x,peak]).all() or min(x)<0 for k,(x,peak) in by.items())):raise ValueError('panel')
    valid=[k for k in by if by[k][1]<=15]
    if not valid:raise ValueError('all unstable')
    return min(valid,key=lambda k:(float(by[k][0].mean()),k!=BASE,k))

def pairs(bit):
    if not 0<=bit<6:raise ValueError('invalid bit')
    return [(k,k+(1<<bit)) for k in range(64) if not k&(1<<bit)]
