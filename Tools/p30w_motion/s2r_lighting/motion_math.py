"""Frame-time joins and independent physical-time windows have different boundaries."""
import numpy as np

def asof(t,frames,limit):
    if t.ndim!=1 or not len(t) or np.any(np.diff(t)<=0) or limit<0:
        raise ValueError('board clock')
    k=t.searchsorted(frames,'right')-1
    return k,(k>=0)&(frames-t[k.clip(min=0)]<=limit)

def bounds(t,start,end):
    if start>end:raise ValueError('reversed')
    return int(t.searchsorted(start)),int(t.searchsorted(end,'right'))

def mode(ok,wz,norm,leg,wheel,cmd,target):
    if not ok:return 'unknown'
    if abs(wz)>=.1:return 'turn'
    if norm<=.05 and leg<=.05 and wheel<=.15 and cmd==0 and target==0:return 'quiet'
    return 'other'

def kind(old,candidate,added):
    labels={(0,0,0):'clear',(0,2,1):'added',(1,1,0):'alarm',(2,2,0):'invalid'}
    try:return labels[old,candidate,added]
    except KeyError as exc:raise ValueError('vote changed') from exc
