"""Exact target transitions; clocks are integer nanoseconds throughout."""
import numpy as np

MS=1_000_000


def large(delta):
    if not np.isfinite(delta):raise ValueError('nonfinite target')
    return int(abs(delta)>=.20)


def jump(t,x,at,end,leg):
    if (t.ndim!=1 or len(t)!=len(x) or np.any(np.diff(t)<=0) or
        not np.isfinite(x).all() or not t[0]<at<end<=t[-1]):raise ValueError('support')
    i=t.searchsorted(at)
    if t[i]!=at:raise ValueError('unaligned')
    u=x[i];last=x[i-1];delta=u-last
    previous=np.flatnonzero(np.diff(x[:i])!=0)+1
    stamp=t[previous[-1]] if len(previous) else None
    def duration(hit):
        first=np.flatnonzero(hit&(t>at)&(t<=end))
        end_ns=t[first[0]] if len(first) else end
        return (end_ns-at)/MS,int(not len(first))
    held,censored=duration(x!=u)
    over,limit=(duration((x-last)*np.sign(delta)<.2) if leg and large(delta) else (None,None))
    return dict(prior=last,new=u,delta=delta,previous_ms=(at-stamp)/MS if stamp is not None else None,
                held_ms=held,held_censored=censored,over_ms=over,over_censored=limit)


def cross(diff,threshold):
    active=np.abs(diff)>=threshold
    hits=np.flatnonzero(active[:-2]&active[1:-1]&active[2:])
    return hits[0]*.5 if len(hits) else None


def command(raw,release,off,axis):
    out=raw.copy()
    if axis is None:return out
    if axis=='hips':out[release:off,:4,0]=raw[release-1,:4,0]
    else:out[release:off,axis]=raw[release-1,axis]
    return out
