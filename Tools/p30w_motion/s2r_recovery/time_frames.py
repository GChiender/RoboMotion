"""Recover the observation pair used to produce a stand action. No device interfaces."""
import numpy as np
from s2r_clock.edge import need

def pick(t,stamp,guard):
    need(t.ndim==1 and t.dtype.kind=='i' and (t[1:]>t[:-1]).all() and guard>=0,'clock')
    i=int(t.searchsorted(int(stamp)-int(guard))-1)
    need(i>=0,'history')
    return i

def interval(t,stamp,i):
    need(0<=i<=pick(t,stamp,0),'noncausal')
    return (max(0,int(stamp-t[i+1])) if i+1<len(t) else 0,int(stamp-t[i]))

def common(x):
    if not x:return None
    a=max(k[0] for k in x)
    b=min(k[1] for k in x)
    return (a,b) if b>a else None

def unique(errors):
    e=np.asarray(errors)
    need(e.ndim==1 and np.isfinite(e).all() and (e>=0).all(),'loss')
    hits=np.flatnonzero(e<=1e-6)
    return int(hits[0]) if len(hits)==1 else None

def residual(t,u,cmd,at):
    """t is the preceding 100 Hz publication schedule. No request at/after trigger."""
    from s2r_contact import policy_clock as pc
    from pathlib import Path
    from unittest.mock import patch
    prefix=t[t<at]
    keep=u<at
    u=u[keep];cmd=cmd[keep]
    need(cmd.shape==(len(u),3) and np.all(np.diff(prefix)>0) and np.all(np.diff(u)>0),'clocks')
    grid=np.r_[prefix[-300:],at]
    index=u.searchsorted(grid-1_450_000)-1
    valid=np.flatnonzero(index>=0)
    grid=grid[valid];index=index[valid]
    need(len(grid)>50 and np.max(np.abs(np.diff(grid)-10_000_000))<1_000_000,'clock gap')
    need(np.max(grid-u[index])<52_000_000 and not cmd[index[-1]].any(),'release')
    scratch=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_recovery/timing'
    with patch.object(pc,'WORK',scratch):
        return pc.smooth(np.vstack([cmd[index],np.zeros((18,3))]))[-19::2]

def choose(v):
    need(len(v)==4 and max(v)<=7 and min(v)>=0,'hits')
    peak=max(v)
    if peak<5 or v.count(peak)!=1:return None
    return divmod(v.index(peak),2)
