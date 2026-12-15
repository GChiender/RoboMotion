"""Latest arrived MIT at each substep, without interpolating packets."""
import numpy as np


def ids(times,start,delay,steps):
    if (times.dtype!=np.int64 or delay.dtype.kind!='i' or steps<=0 or (delay<0).any()
            or len(times)<2 or (np.diff(times)<=0).any()):raise ValueError('time order')
    t=start+(np.arange(steps)[:,None]-delay)*500000
    idx=times.searchsorted(t,side='right')-1
    if idx.min()<0 or (t-times[idx]).max()>4000000:raise ValueError('missing input')
    lo=idx.min()
    for lag in np.unique(delay):
        cols=delay==lag
        slots=(times[lo:idx.max()+1]-start+499999)//500000+lag
        grid=np.arange(steps)
        independent=np.repeat(np.arange(lo,idx.max()+1),
            np.diff(np.r_[slots,steps].clip(0,steps)))
        if (idx[:,cols]!=independent[:,None]).any():raise ValueError('time reconstruction')
    return idx
