"""Causal timestamp guard and value-equivalent delay intervals. All inputs in ns."""
import numpy as np

LIMIT=2000000

def timeline(t,q,d):
    for x in (t,q):
        if x.ndim!=1 or not len(x) or x.dtype.kind!='i' or not (np.diff(x)>0).all():
            raise ValueError('ascending clock')
    guard=np.asarray(d)
    if guard.dtype.kind!='i' or guard.shape not in [(),q.shape] or not ((guard>=0)&(guard<=LIMIT)).all():
        raise ValueError('guard')
    ix=t.searchsorted(q-guard)-1
    if min(ix)<0 or np.max(q-t[ix])>52000000:raise ValueError('coverage')
    return ix

def partitions(t,v,q):
    """A step changes only at q-t_i, and equal consecutive values are equivalent."""
    timeline(t,q,0)
    timeline(t,q,LIMIT)
    if v.shape!=(len(t),3) or not np.isfinite(v).all():raise ValueError('SE2')
    changes=t[1:][np.any(v[1:]!=v[:-1],axis=1)]
    left=changes.searchsorted(q-LIMIT)
    right=changes.searchsorted(q)
    cuts={0,LIMIT+1}
    for i in np.flatnonzero(left!=right):
        cuts.update(map(int,q[i]-changes[left[i]:right[i]]))
    bounds=sorted(cuts)
    return [(a,b-1) for a,b in zip(bounds,bounds[1:])]

def period(q,a,b):
    if b<=a:raise ValueError('anchors')
    return (q>=a)&((q-a)%(b-a)==0)
