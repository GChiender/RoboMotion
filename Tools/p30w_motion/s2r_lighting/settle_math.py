"""Use half-open 20 ms bins, with all physical samples checked independently."""
import numpy as np

XY=.010
SPIN=.050
DT=.0005


def intervals(mask):
    if mask.ndim!=1 or mask.dtype.kind!='b':
        raise ValueError('boolean bins')
    return [tuple(map(int,p)) for p in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)]


def window(speed,spin,lo,hi):
    if (speed.ndim!=1 or speed.shape!=spin.shape or not 0<=lo<hi<=len(speed) or
            not np.isfinite([speed,spin]).all() or np.min([speed,spin])<0):
        raise ValueError('peak bins')
    for i,j in intervals((speed[lo:hi]<=XY)&(spin[lo:hi]<=SPIN)):
        if j-i>=10:
            a=i+lo
            return (a,(np.flatnonzero(speed[a:hi]>XY)+a).tolist(),
                    (np.flatnonzero(spin[a:hi]>SPIN)+a).tolist())
    raise ValueError('no full quiet interval before restart')


def path(xy):
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all():
        raise ValueError('position boundaries')
    d=(xy-xy[0])*1000
    return dict(net_mm=np.linalg.norm(d[-1]),distance_mm=np.linalg.norm(np.diff(d,axis=0),axis=1).sum(),
                excursion_mm=np.linalg.norm(d,axis=1).max(),dx_mm=d[-1,0],dy_mm=d[-1,1])
ARMS=('replay','fixed','dry','slippery','normal_only')


def sampled(x):
    """First row is the starting boundary, then 40 physical updates for each interval."""
    if x.ndim!=2 or x.shape[1]!=13 or len(x)<41 or (len(x)-1)%40 or not np.isfinite(x).all():
        raise ValueError('incomplete dynamics')
    xy=np.hypot(x[1:,7],x[1:,8])
    spin=np.linalg.norm(x[1:,10:13],axis=1)
    n=int(xy.argmax())
    active=np.flatnonzero(xy>XY)
    return dict(**path(x[:,:2]),peak_mm_s=xy[n]*1000,peak_ms=(n+1)*.5,
                first_xy_ms=(active[0]+1)*.5 if len(active) else None,
                last_xy_ms=(active[-1]+1)*.5 if len(active) else None,
                peak_spin_rad_s=spin.max(),xy_active_bins=(xy.reshape(-1,40).max(1)>XY).sum(),
                spin_active_bins=(spin.reshape(-1,40).max(1)>SPIN).sum(),
                xy_active_ms=len(active)*.5,spin_active_ms=(spin>SPIN).sum()*.5)


def targets(arm,src,q):
    if arm not in ARMS or src.shape!=(16,6) or q.shape!=(12,) or not np.isfinite(src).all() or not np.isfinite(q).all():
        raise ValueError('target position')
    out=src.copy()
    if arm=='fixed':out[:12,0]=q
    return out
