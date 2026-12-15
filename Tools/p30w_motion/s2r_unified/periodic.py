"""Local paired clock audit. Row numbers are not packet sequence numbers."""
import numpy as np
MS=1_000_000
PERIOD=146760*MS

def breaks(seq):
    a=np.asarray(seq,dtype=np.int64)
    if np.any((a<0)|(a>=200)):
        raise ValueError('MIT counter')
    return (np.flatnonzero(np.diff(a)%200!=1)+1).tolist()


def epochs(rows,spans):
    starts,ends=np.asarray(spans).T
    if (np.any(starts>=ends) or np.any(ends[:-1]>starts[1:]) or np.any(np.diff(rows[:,1])<0)):
        raise ValueError('connection order')
    head=rows[:,1].searchsorted(starts)
    tail=rows[:,1].searchsorted(ends)
    if (tail-head).sum()!=len(rows):
        raise ValueError('unassigned packets')
    return [rows[l:r] for l,r in zip(head,tail)]


def around(a,h):
    lo=max(1,int(a[:,1].searchsorted(h-50*MS)))
    hi=int(a[:,1].searchsorted(h+50*MS,side='right'))
    if hi<=lo:return None,None
    return tuple((np.argmax(np.diff(a[lo-1:hi,:2],axis=0),axis=0)+lo).tolist())


def scan(time,ms):
    return (np.flatnonzero(np.diff(time)>ms*MS)+1).tolist()
