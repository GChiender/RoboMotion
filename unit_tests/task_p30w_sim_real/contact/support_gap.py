"""SR9 geometric screening and directed crossings on unshifted board timestamps."""
import numpy as np

MS=1_000_000


def corrections(clearance,projection):
    if (clearance.shape!=projection.shape or clearance.ndim!=2 or clearance.shape[1]!=4
            or not len(clearance) or not np.isfinite(clearance).all() or not np.isfinite(projection).all()
            or (projection<=1e-6).any() or (projection>1+1e-12).any()):
        raise ValueError('unobservable support radius')
    return np.median(clearance/projection,axis=0)


def checked(t,v,first,last):
    if t.dtype!=np.int64 or t.ndim!=1 or len(v)!=len(t):
        raise ValueError('expected integer board nanoseconds and parallel samples')
    mask=(t>=first*MS)&(t<last*MS)
    a=t[mask]
    if (len(a)<3 or a[0]-first*MS>4*MS or last*MS-a[-1]>4*MS
            or np.any(np.diff(t)<=0) or np.any(np.diff(a)>4*MS) or not np.isfinite(v[mask]).all()):
        raise ValueError('bad board-clock coverage')
    return mask


def stationary(t,v):
    mask=checked(t,v,800,1200)
    if v.shape!=(len(t),12) or abs(v[mask]).max()>.02:
        raise ValueError('expected a stationary 12-axis leg pose')
    return mask


def first(t,flag):
    ids=np.flatnonzero(flag[:-2]&flag[1:-1]&flag[2:])
    return int(t[ids[0]]) if len(ids) else None


def onset(t,v,threshold,sign):
    if threshold<=0 or sign not in (-1,1) or v.shape!=t.shape:
        raise ValueError('invalid threshold')
    mask=checked(t,v,-30,300)
    center=np.median(v[mask&(t<0)])
    return first(t,mask&(t>=0)&(sign*(v-center)>=threshold))


def deceleration(t,v,sign,end_ms):
    if sign not in (-1,1) or v.shape!=t.shape:
        raise ValueError('invalid series')
    mask=checked(t,v,180,end_ms)
    if first(t,mask&(t<220*MS)&(sign*v>=1.)) is None:
        return None
    when=first(t,mask&(t>=220*MS)&(sign*v<1.))
    if when is None or sign*v[t.searchsorted(when)-1]<1.:
        return None
    return when
