"""Wheel feedback diagnosis on board clocks, not a controller."""
import numpy as np

def position_usable(q):
    return bool(np.isfinite(q).all() and np.ptp(q)>0 and np.max(np.abs(q))<12.49)

def average(x,n):
    if not 1<=n<=len(x):raise ValueError('window')
    return np.vstack([np.full((n-1,x.shape[1]),np.nan),np.lib.stride_tricks.sliding_window_view(x,n,axis=0).mean(-1)])

MS=1_000_000
def bracket(t,y,on,stop,bias=0.):
    from s2r_station.timing_math import response
    if (np.diff(t)<=0).any() or len(t)!=len(y) or not np.isfinite(y).all():raise ValueError('clock or values')
    return response(t,np.maximum(0,abs(y).max(axis=1)+bias),on,stop,4*MS)

def angular_windows(t,q,v,lags,width=10):
    """Compare angle change against trapezoidal wheel-speed integration over identical windows.

    Positive shift means the packet velocity series is read later than position.
    This is an offline relative timing diagnostic, never an applied relabel.
    """
    if len(q)!=len(t) or len(v)!=len(t) or not np.isfinite([q,v]).all() or (np.diff(t)<=0).any():
        raise ValueError('missing or invalid feedback')
    left=max(0,-min(lags))
    right=max(0,max(lags))
    starts=np.arange(left,len(q)-width-right)
    if not len(starts):return {}
    dt=np.diff(t)
    bad=np.r_[0,np.cumsum(dt>4*MS)]
    support=bad[starts+width+right]==bad[starts-left]
    view=np.lib.stride_tricks.sliding_window_view(q,width+1)[starts]
    inside=(np.abs(view).max(axis=1)<12.49)&(np.ptp(view,axis=1)>0.)
    ids=starts[support&inside]
    if not len(ids):return {}
    dt=dt/1e9
    area=np.r_[0.,np.cumsum(.5*(v[:-1]+v[1:])*dt)]
    estimate=(q[ids+width]-q[ids])/((t[ids+width]-t[ids])/1e9)
    result={}
    for k in lags:
        index=ids+k
        vel=(area[index+width]-area[index])/((t[index+width]-t[index])/1e9)
        result[int(k)]=(len(index),float(np.sqrt(np.mean((estimate-vel)**2))),
                        float(np.median(t[index]-t[ids])/MS),float(np.sqrt(np.mean(estimate**2))))
    return result

def effort_input(t,mt,mit,v,ids,lag,delta):
    """Diagnostic design only. Positive delta reads later velocities."""
    cutoff=t[ids]-lag*MS
    j=mt.searchsorted(cutoff,'right')-1
    if min(j)<0 or max(cutoff-mt[j])>4*MS or min(ids)+delta<0 or max(ids)+delta>=len(v):
        raise ValueError('support')
    return mit[j,:,4]*(mit[j,:,1]-v[ids+delta])+mit[j,:,2]
