"""Delayed command delivery diagnostics. Developer comparison only."""
from itertools import permutations
import numpy as np
from .brake import require

DELAY=5_000_000


def delivery(code,mode,grid,tx,hold,instant,delayed):
    require(type(code) is int and 0<=code<=15 and mode in ('edge','all') and
            all(t.ndim==1 and t.dtype==np.int64 and len(t)>1 and np.min(np.diff(t))>0 for t in (grid,tx))
            and instant.shape==delayed.shape==(len(grid),16,6),'branch masks')
    q=tx.searchsorted(hold)
    k=grid.searchsorted(hold)
    require(0<q<len(tx) and tx[q]==hold and 0<k<len(grid) and tx[q-1]<=grid[k-1],'hold coverage')
    out=instant.copy()
    selected=np.array([(code>>j)&1 for j in range(4)])==1
    ids=np.arange(12,16)[selected]
    if mode=='all':
        out[:,ids]=delayed[:,ids]
    else:
        r=grid.searchsorted(hold+DELAY)
        out[k:r,ids]=instant[k-1,ids]
        out[r:,ids]=delayed[r:,ids]
    return out


def contributions(costs):
    require(costs.shape==(16,) and np.isfinite(costs).all(),'complete factorial')
    values=np.zeros(4)
    for order in permutations(range(4)):
        active=0
        for k in order:
            next_mask=active|(1<<k)
            values[k]+=costs[next_mask]-costs[active]
            active=next_mask
    values/=24.
    require(abs(sum(values)-costs[-1]+costs[0])<1e-9,'closure')
    return values
