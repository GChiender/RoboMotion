"""Offline onset ablation, all decisions restricted to information available at the initial state."""
import numpy as np


def stationary(a,arrival,t,h,v,tu,hu,gyro,tc,hc,cmd):
    def recent(ts,hs,z,gap):
        ok=(ts>=a-30_000_000)&(ts<=a)&(hs<=arrival)
        if (not np.any(ok) or np.diff(np.r_[a-30_000_000,ts[ok],a]).max()>=gap*1_000_000
            or np.any(np.diff(ts[ok])<=0) or np.any(np.diff(hs[ok])<0)):return None
        return z[ok]
    q=recent(t,h,v,4)
    w=recent(tu,hu,gyro,10)
    u=recent(tc,hc,cmd,4)
    return (q is not None and w is not None and u is not None and
            np.max(abs(q))<.05 and np.linalg.norm(w,axis=1).max()<.03 and not np.any(u))


def settle(force,weight):
    """Smallest downward displacement that produces weight; fallback if unbracketed."""
    lo,hi=0.,.010
    if force(hi)<weight or force(lo)>=weight:return 0.
    for _ in range(20):
        x=.5*(lo+hi)
        if force(x)<weight:lo=x
        else:hi=x
    return hi


def compare(src,dst):
    if set(src)!=set(dst):raise ValueError('support')
    first={k for k,v in src.items() if v is not None}
    last={k for k,v in dst.items() if v is not None}
    both=sorted(first&last)
    def err(x):return np.mean([abs(x[k][0]) for k in both]) if both else None
    return dict(new=len(last-first),lost=len(first-last),common=len(both),
            before_ok=sum(src[k][1] for k in both),after_ok=sum(dst[k][1] for k in both),
            before_mae=err(src),after_mae=err(dst),change_ms=err(dst)-err(src) if both else None)
