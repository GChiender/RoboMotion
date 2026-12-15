"""Pre-seed support-envelope derivative. Fixed historical samples only."""
import numpy as np

def estimate(times,joint,height):
    t,j,h=map(np.asarray,(times,joint,height))
    if (any(x.shape!=(5,) for x in (t,j,h)) or t.dtype.kind!='i' or j.dtype.kind!='i'
        or not np.all((h>.30)&(h<.9)) or not np.all((t-j>=0)&(t-j<=4_000_000))
        or j[0]<=0 or np.any(np.diff(j)<=0) or not np.all((np.diff(t)>0)&(np.diff(t)<=10_000_000))):
        raise ValueError('invalid or non-causal height samples')
    rel=(t-t[-1])*1.e-9
    x=rel-rel.mean()
    return float(x@(h-h.mean())/(x@x))
