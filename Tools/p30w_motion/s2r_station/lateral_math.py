"""Board-clock projection of a prediction. Never shift either series to fit."""
import numpy as np


def held(source, values, times, max_age):
    k=source.searchsorted(times,'right')-1
    if (len(values)!=len(source) or (np.diff(source)<=0).any() or
            k.min()<0 or (times-source[k]).max()>max_age):
        raise ValueError('stale or missing')
    return values[k]

MS=1_000_000


def causal_grid(t,left):
    """First phase-aligned firing grid at or after the calibration cutoff."""
    return left+(t-left)%(20*MS)


def compare(a,b):
    if a['status']!='observed' or b['status']!='observed':
        return None,None,None,'unknown'
    lo=b['lo_ms']-a['hi_ms']
    hi=b['hi_ms']-a['lo_ms']
    tag='within' if -4<=lo<=hi<=4 else 'outside' if hi< -4 or lo>4 else 'uncertain'
    return lo,hi,b['hi_ms']-a['hi_ms'],tag


def edge(t,i,on,count=1):
    return dict(status='observed',lo_ms=(t[i-1]-on)/MS,hi_ms=(t[i]-on)/MS,
                confirm_ms=(t[i+count-1]-on)/MS)


def leg(t,q,on,kd):
    """First leg-group deviation sustained on three consecutive samples before KD."""
    a=t.searchsorted(on-500*MS,'right')-1
    i,j=t.searchsorted([on,kd])
    if a<0 or not a<i<j<len(t):
        return dict(status='short')
    dev=np.max(np.abs(q-q[i-1]),axis=1)
    if dev[a:i].max()>.02:
        return dict(status='active_baseline')
    for k in range(i,j-2):
        if (dev[k:k+3]>.02).all():
            return edge(t,k,on,3)
    return dict(status='no_crossing')


def wheels(t,dq,on,enter,threshold):
    """Same detector at stricter levels. Reject runs crossing the mode boundary."""
    from .timing_math import response
    return response(t,np.abs(dq).max(1)*(.05/threshold),on,enter,4*MS)
