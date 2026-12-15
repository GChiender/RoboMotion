"""Chronology and visibility calculated from archived records only."""
import numpy as np
from .transport import require

MS=1000000

def headroom(first,last,prior,decode):
    require(first<=last and first<=decode,'time inversion')
    return max(0,last-max(first,prior,decode))

def bracket(t,h,v,now):
    """Latest past IMU packet and earliest sample at/after frame. No future substitutions."""
    left=min(t.searchsorted(v,'right'),h.searchsorted(now,'right'))-1
    right=t.searchsorted(v)
    valid=left>=0 and 0<=v-t[left]<=10*MS
    support=valid and right<len(t) and h[right]<=now and t[right]-t[left]<=10*MS
    return (left if left>=0 else None,right if right<len(t) else None,bool(valid),bool(support))


def acceleration(lead,decode,guard,previous):
    """Optimistic local decode-only advance when earlier pair may unblock the current gate."""
    require(min(lead,decode,guard,previous)>=0,'duration')
    if guard==0:return min(lead,decode)
    return min(guard+min(lead,decode),previous)

def releases(base,queues,estimates,floors):
    require(min(queues)>=0 and len(queues)==len(estimates)==len(floors)==2,'two views')
    residuals=[e-q for q,e in zip(queues,estimates)]
    require(min(residuals)>=0 and all(f is None or f>=0 for f in floors),'earlier than dequeue')
    delayed=[q+max(t,f or 0) for q,t,f in zip(queues,residuals,floors)]
    return tuple(t+max(0,base-max(delayed)) for t in delayed)
