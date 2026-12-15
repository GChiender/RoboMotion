"""One-shot measured initial conditions. No use of future state for seeding."""
import numpy as np
from .factor import require

def before(t,at,limit):
    i=int(t.searchsorted(at,side='right'))-1
    require(i>=0 and 0<=at-t[i]<=limit and np.all(np.diff(t)>0),'stale initial state')
    return i
def correction(j,vel):
    require(j.shape==(4,3,len(vel)) and np.isfinite(j).all() and np.isfinite(vel).all(),'wheel kinematics')
    return -np.median(j@vel,axis=0)
def rank(rows):
    keys={r['key'] for r in rows}
    require(len(keys)==9 and all(r['session']=='C' and np.isfinite(r['err']) for r in rows),'training cohort')
    grid={(r['key'],r['lead'],r['model']) for r in rows}
    require(len(grid)==len(rows)==72 and grid=={(s,t,m) for s in keys for t in (0,120) for m in range(4)},'partial block')
    return min(range(4),key=lambda i:sum(abs(r['err']) for r in rows if r['model']==i))
