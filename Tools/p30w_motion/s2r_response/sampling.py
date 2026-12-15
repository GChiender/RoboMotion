import numpy as np
from .params import local_times,require,MS
def schedule(clock,step,queries,delay):
    require(delay.ndim==1 and delay.dtype.kind=='i' and (delay>=0).all() and queries.ndim==1 and
        queries.dtype.kind=='i' and (np.diff(queries)>0).all(),'input clock')
    ix=local_times(clock,queries[:,None]-delay,step)
    require(np.all(np.diff(clock[ix.min():ix.max()+1])<=step),'sequence gap')
    return ix

def slices(t):
    require(len(t)>=11 and t.dtype.kind=='i' and np.all(np.diff(t)==20*MS),'series')
    return t[:-10:10]
