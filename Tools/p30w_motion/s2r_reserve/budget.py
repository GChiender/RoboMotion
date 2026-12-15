"""Worst-phase time bounds with a constant pair latency and a serial inference worker."""
import numpy as np

def allowance(ts,srv,margin):
    ts,srv,margin=[np.asarray(a,dtype=np.int64) for a in (ts,srv,margin)]
    if not (ts.ndim==1 and ts.shape==srv.shape==margin.shape and len(ts)>1 and
      np.all(np.diff(ts)>0) and np.all(srv>0) and np.all(margin>=0)):
        raise ValueError('noncausal input')
    total=np.cumsum(srv)
    done=np.maximum.accumulate(ts-np.r_[0,total[:-1]])+total
    return int(np.min(ts[:-1]+230000000-margin[:-1]-done[1:]))
