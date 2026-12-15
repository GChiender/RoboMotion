"""Parameter selection and body-relative kinematics for the offline P30W replay."""
import numpy as np
from s2r_newaisle.grip import FIT,ARMS

def holding(wheels):
    if (wheels.shape!=(4,6) or not np.isfinite(wheels).all() or wheels[:,3].any()
        or not (wheels[:,4]==wheels[0,4]).all() or wheels[0,4] not in (3.,5.)
        or (wheels[:,5]<=0.).any() or (wheels[0,4]==5. and wheels[:,1].any())):
        raise ValueError('unrecognized MIT mode')
    return bool(wheels[0,4]==5.)

def shape(q):
    """Trunk-frame centres for four wheel cylinders in FL FR RL RR order, metres."""
    if q.ndim!=2 or q.shape[1]!=12 or not np.isfinite(q).all():raise ValueError('leg positions')
    hip,thigh,calf=np.hsplit(q,3)
    x=[.3015,.3015,-.3015,-.3015]-.32*(np.sin(thigh)+np.sin(thigh+calf))
    z=-.32*(np.cos(thigh)+np.cos(thigh+calf))
    sides=np.array([1.,-1.,1.,-1.])
    local=.21279*sides
    return np.stack([x,.067*sides+np.cos(hip)*local-np.sin(hip)*z,
                     np.sin(hip)*local+np.cos(hip)*z],axis=2)

METRICS=('hold','wheel_rmse','leg_rmse','gyro_rmse','tilt_rmse_deg')
def rank(rows):
    table={(r['clip'],r['arm']):r for r in rows}
    if (len(table)!=len(rows) or set(table)!={(s,a) for s in FIT for a in (0.,.01,*ARMS)}
        or any(not np.isfinite(r[k]) or r[k]<=0 for r in rows for k in METRICS)):
        raise ValueError('incomplete, invalid or leaked scores')
    result=[]
    for a in (0.,.01,*ARMS):
        rel=[sum(table[c,a][k]/table[c,0][k] for c in FIT)/len(FIT) for k in METRICS]
        result.append(dict(arm=a,cost=.5*rel[0]+sum(rel[1:])/8,**dict(zip(METRICS,rel,strict=True))))
    return result

def select(rows):
    values=[r for r in rank(rows) if r['arm'] in ARMS]
    return tuple(min(values,key=lambda r:(r[k],r['arm']))['arm'] for k in ('cost','hold'))

def center(x):
    if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():raise ValueError('wheel matrix')
    return x-x.mean(axis=1,keepdims=True)

def travel(t,rate):
    if (t.ndim!=1 or len(t)<2 or t.dtype!=np.int64 or rate.shape!=(len(t),4)
        or not np.isfinite(rate).all() or not np.all((np.diff(t)>0)&(np.diff(t)<=4_000_000))):
        raise ValueError('wheel support')
    return np.vstack((np.zeros(4),np.cumsum((rate[1:]+rate[:-1])*.5e-9*np.diff(t)[:,None],axis=0)))
