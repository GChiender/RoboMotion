"""Offline near-zero resistance contrast and translation-invariant contact checks."""
from itertools import product
import numpy as np

DEV=('CL2','CL3','CR1','CR2')
CHECK=('D1','D2')
GRID=dict(enumerate([(0.,.03),*product((.05,.20,.50),(.03,.15))]))
SCORE=('leg','wheel','gyro','inclination','abs_yaw')


def force(v,slot):
    if slot not in GRID:raise ValueError('unknown torque profile')
    a,b=GRID[slot]
    return -a*v/np.sqrt(v*v+.0004)/(1.+(v/b)**2)


def switch_slots(walking):
    x=np.asarray(walking)
    if x.ndim!=1 or not x.size or x[0] or not np.isin(x,(0,1)).all():
        raise ValueError('mode sequence')
    x=x.astype(bool)
    return (~x)*np.cumsum(np.r_[False,x[:-1]&~x[1:]])


def choose(rows):
    """Predeclare equal case weights. Rank changes only; a poor best is still diagnostic."""
    ix={(r['series'],r['slot']):r for r in rows}
    if len(ix)!=len(rows) or set(ix)!=set(product(DEV,GRID)):raise ValueError('C only, full grid')
    vals=np.array([[[ix[k,i][m] for m in SCORE] for k in DEV] for i in GRID])
    if not np.all(np.isfinite(vals)&(vals>=0)):raise ValueError('score')
    def rank(keep):
        scores=vals[:,keep,:].mean(axis=1)
        if np.any(scores[0]<=0):raise ValueError('empty reference')
        loss=(scores/scores[0]).mean(axis=1)
        return int(np.argmin(loss[1:])+1),loss,scores
    winner,loss,scores=rank(slice(None))
    omitted={k:rank(np.arange(len(DEV))!=i)[0] for i,k in enumerate(DEV)}
    return winner,omitted,[dict(slot=i,cap_Nm=a,knee_rad_s=b,relative=float(loss[i]),
                                **dict(zip(SCORE,scores[i],strict=True))) for i,(a,b) in GRID.items()]


def residual(x):
    """Fit a common unknown horizontal base velocity. Also allow one lifted wheel per frame."""
    x=np.asarray(x,dtype=float)
    if x.shape[-2:]!=(4,2) or not np.all(np.isfinite(x)):raise ValueError('wheel velocity')
    e=x-x.mean(axis=-2,keepdims=True)
    sq=(e*e).sum(axis=-1)
    total=sq.sum(axis=-1)
    best=(total-(4/3)*sq.max(axis=-1))/3
    return np.sqrt(total/4),np.sqrt(np.maximum(0.,best))
