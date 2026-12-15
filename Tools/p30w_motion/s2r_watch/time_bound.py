"""Causal constraints on two clocks. All timestamps are integer ns."""
from bisect import bisect_right,bisect_left
import numpy as np

MS=1_000_000
PPM=1_000_000
WIDTH=2_000*MS
def cut(x,y,t,rx):
    """Upper slice index on a stream with increasing event and receipt times."""
    if len(x)!=len(y):raise ValueError('length')
    return min(bisect_right(x,t),bisect_right(y,rx))

def history(streams,t,rx):
    selected=[]
    for x,y in streams:
        a=bisect_left(x,t-WIDTH)
        b=cut(x,y,t,rx)
        if a>=b or x[a]>t-WIDTH+20*MS or x[b-1]<t-20*MS:return None
        selected.append(np.stack([x[a:b],y[a:b]]))
    if not selected:return None
    items=np.hstack(selected)
    return items[:,np.argsort(items[0],kind='stable')]

def band(x,y,t,ppm):
    """Return minimum supported delay cap plus endpoint constraints.

    y[i]=x[i]+b(x[i])+latency[i], |b(t)-b(s)| <= ppm*abs(t-s)/1e6.
    At a fixed latency cap L, each input offset lies in [y-x-L, y-x].
    Feasibility requires every pair of input intervals to be compatible.
    Compute the exact cap via prefix extrema in a shifted integer coordinate.
    """
    if not 0<=ppm<PPM or type(ppm)!=int or len(x)!=len(y) or not len(x):raise ValueError('samples')
    if x[0]<t-WIDTH or x[-1]>t or np.any(x[1:]<x[:-1]):raise ValueError('order')
    base=int(y[0])-int(x[0])
    d=y-x-base
    if np.max(np.abs(d))>10*WIDTH:raise ValueError('offset jump')
    d=d*PPM
    delta=(t-x)*ppm
    upper=d+delta
    lower=d-delta
    # j>=i: d_j-d_i-p*(x_j-x_i) = upper_j - upper_i
    pos=int(np.max(upper-np.minimum.accumulate(upper)))
    neg=int(np.max(np.maximum.accumulate(lower)-lower))
    lo=int(t)+base+int(np.max(lower))//PPM
    hi=int(t)+base+(int(np.min(upper))+PPM-1)//PPM
    return (max(pos,neg)+PPM-1)//PPM,lo,hi

def project(result,cap):
    """Conservative outward rounding. Never output a range for an impossible history."""
    if type(cap)!=int or cap<0:raise ValueError('cap')
    if result is None or result[0]>cap:return None
    return result[1]-cap,result[2]

def guarded(expiry,dates,guards):
    if len(dates)!=2 or len(guards)!=2 or any(d is None for d in dates):return None
    return min(expiry,min(d[0] for d in dates)+250*MS-max(guards))
