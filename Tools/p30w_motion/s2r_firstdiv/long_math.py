"""Pure operations on simulated motors and retrospective error time series."""
import numpy as np
from s2r_floorframe.turn_long import first
MS=10**6
WINDOW=40

def measurements(t,v,b,limit,span):
    if (len(t)<2 or t.shape!=v.shape or not np.isfinite(v).all() or
          t[0]<=b or t[0]-b>limit*MS or t[-1]>=b+span*MS or b+span*MS-t[-1]>limit*MS or
          not 0<np.diff(t).min()<=np.diff(t).max()<=limit*MS):
        raise ValueError('coverage')
    labels=(t-b)//(WINDOW*MS)
    n=span//WINDOW
    count=np.bincount(labels)[:n]
    if len(count)!=n or not n or np.any(count==0):raise ValueError('empty window')
    return np.sqrt(np.bincount(labels,weights=v*v)[:n]/count)

def onset(t,v,b,h,g,span):
    rms=measurements(t,v,b,g,span)
    starts=np.flatnonzero(rms>h)
    a=first(t,abs(v),h,g)
    return (int(starts[0]*WINDOW) if len(starts) else None,(a-b)/MS if a else None)

def direction(up):
    """Roll and pitch in degrees, each relative to horizontal."""
    return np.degrees(np.c_[np.arctan2(up[:,1],up[:,2]),
                            -np.arcsin(np.clip(up[:,0],-1.,1.))])

def feedback(base,delta,kd,bound):
    total=base.copy()
    total[:12]+=delta[:12]
    total[12:]+=kd[12:]*delta[12:]
    return np.clip(total,-bound,bound)

def act(cmd,q,v,delta,bound):
    p,r,ff,kp,kd,cap=cmd.T
    return feedback(ff+kp*(p-q)+kd*(r-v),delta,kd,np.minimum(bound,cap))
