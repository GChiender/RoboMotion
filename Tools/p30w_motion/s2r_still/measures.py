"""Independent reconstruction on delivered pairs and archived integrator peaks."""
import numpy as np
from s2r_lighting.settle_math import window,path

def holds(ob):
    enabled=(ob[:,7]==1)&(ob[:,19]==1)&(ob[:,18]==0)&np.isin(ob[:,14],(0,1))
    ix=np.arange(len(ob))
    delivered=np.maximum.accumulate(np.where(enabled&(ob[:,14]==1),ix,-1))
    cleared=np.maximum.accumulate(np.where(enabled,-1,ix))
    return delivered>cleared

def residual(positions,speed,spin,start,end):
    if positions.shape!=(len(speed)+1,2):raise ValueError('position boundaries')
    k,x,y=window(speed,spin,start,end)
    confirmed=k+10
    if confirmed>=end:raise ValueError('no post-window observations')
    measure=path(positions[confirmed:end+1])
    return dict(quiet_ms=20*(k-start),after_peak=1000*speed[confirmed:end].max(),
                spin_peak=spin[confirmed:end].max(),bins=len(set(x)|set(y)),shift_mm=measure['net_mm'],
                travel_mm=measure['distance_mm'],max_mm=measure['excursion_mm'])
