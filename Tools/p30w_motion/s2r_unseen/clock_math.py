"""Offline MIT application schedule. Independent of all measured joint and IMU values."""
import numpy as np
MS=1_000_000
DELAY=np.repeat([4*MS,0],[4,12])

def plan(t,published):
    if any(v.ndim!=1 or v.dtype.kind!='i' or len(v)==0 or np.any(np.diff(v)<=0) for v in (t,published)):
        raise ValueError('nonmonotone')
    query=t[:,None]-DELAY
    ids=published.searchsorted(query,'right')-1
    if ids.min()<0 or (query-published[ids]).max()>4*MS:
        raise ValueError('missing or stale')
    return ids

SIGN=np.array([1.,-1.,-1.,1.])

def inject(branch,proposal,observed):
    out=proposal.copy()
    if branch in ('diag','rest'):
        d=observed[12:,1]-proposal[12:,1]
        q=SIGN*(SIGN@d/4)
        out[12:,1]+=q if branch=='diag' else d-q
        return out
    group={'base':slice(0,0),'legs':slice(12),'wheels':slice(12,16),'all':slice(16)}[branch]
    out[group]=observed[group]
    return out
