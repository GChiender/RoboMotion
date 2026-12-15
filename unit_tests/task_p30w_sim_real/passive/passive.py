"""Offline auxiliary checks for the four legacy P30W damping events."""
import numpy as np


def static_scale(moments):
    """Round a gravity-load reference, not a measurement of dry friction."""
    if (moments.ndim != 2 or moments.shape[1] != 4 or len(moments) < 2
            or not np.isfinite(moments).all()):
        raise ValueError('need four finite joint moments across time')
    return float(np.ceil(2*np.median(abs(moments),axis=0).max())/2)


def require_damping(times, control, at, stop):
    take=(times>=at)&(times<=stop)
    x=control[take,:,:6]
    t=times[take]
    if (len(t)<2 or t[0]!=at or stop-t[-1]>4_000_000 or np.any(np.diff(t)>4_000_000)
            or np.any(np.diff(t)<=0) or x.shape!=(len(t),16,6)
            or not np.isfinite(x).all() or not (x==x[0]).all() or np.any(x[:,:,1:4]!=0)
            or not np.array_equal(x[0,:,4],np.tile([5.,5.,5.,2.],4))):
        raise ValueError('incomplete or unexpected damping commands')
