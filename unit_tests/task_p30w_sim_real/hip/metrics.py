"""Board-clock scoring for a pair of rear hips. No free time alignment."""
import numpy as np

MS=1_000_000


def covered(offset, duration):
    take=(offset>=0)&(offset<duration*MS)
    stamps=offset[take]
    if (offset.ndim!=1 or offset.dtype!=np.int64 or len(stamps)<3
            or stamps[0]>4*MS or duration*MS-stamps[-1]>4*MS
            or np.any(np.diff(stamps)>4*MS) or np.any(np.diff(stamps)<=0)):
        raise ValueError("missing, non-monotonic or incomplete board times")
    return take


def fit_score(offset, q, dq, sim_q, sim_dq):
    rows=covered(offset,200)
    base=(offset>=-30*MS)&(offset<0)
    if base.sum()<6 or any(x.shape!=(len(offset),2) for x in (q,dq,sim_q,sim_dq)):
        raise ValueError("need prehistory and two rear hips")
    excursion=q[rows]-np.median(q[base],axis=0)
    qscale=np.mean(excursion**2)
    vscale=np.mean(dq[rows]**2)
    if min(qscale,vscale)<=0 or not np.isfinite([qscale,vscale]).all():
        raise ValueError("no useful excitation")
    loss=.5*(np.mean((sim_q[rows]-q[rows])**2)/qscale+
             np.mean((sim_dq[rows]-dq[rows])**2)/vscale)
    if not np.isfinite(loss):
        raise ValueError("bad simulation")
    return float(loss)


def travel(offset, q, sign):
    rows=covered(offset,300)
    if sign not in (-1,1) or offset.shape!=q.shape or not np.isfinite(q[rows]).all():
        raise ValueError("invalid hip series")
    over=sign*q[rows]>=.2
    ids=np.flatnonzero(over[:-2]&over[1:-1]&over[2:])
    return int(offset[rows][ids[0]]) if len(ids) else None
