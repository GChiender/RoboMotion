"""Independent diagnostic labels on archived samples. No device or control API."""
import numpy as np
from s2r_unified.real_long import extended
from s2r_unified.guard import Evidence

MS=1_000_000

def first_cycle(sequence,stamps,values):
    """Return a zero-based content warning, resetting on broken recorded stream."""
    if len(sequence)!=len(stamps) or len(sequence)!=len(values):
        raise ValueError('unaligned frame input')
    history=[]
    for i,payload in enumerate(values):
        if i and (sequence[i]!=sequence[i-1]+1 or not 0<stamps[i]-stamps[i-1]<150*MS):
            history=[]
        history=(history+[payload])[-11:]
        if extended(history):return i
    return None

def capture(evidence,history,n,t,x,y,theta,images,armed):
    # Reproduce the archived Candidate suffix using the original guard and lag function.
    previous=evidence.last
    evidence.put(n,t,x,y,theta,images,armed)
    if previous!=evidence.last:
        if previous and n!=previous[0]+1:history.clear()
        history.append(tuple(images))
        del history[:-11]
        evidence.periods=tuple(extended(column) for column in zip(*history))
        if armed and not evidence.alarm:
            evidence.alarm=sum(1<<j for j,p in enumerate(evidence.periods) if p)
    return evidence.raw,evidence.moving,*evidence.periods,evidence.alarm,int(evidence.reject())

def raw_change(values):
    a=np.asarray(values)
    if len(a)<2:raise ValueError('at least two observations')
    return int(np.any((a[1:]!=a[:-1]).reshape(len(a)-1,-1),axis=1).sum())

def flat_residual(prev,curr):
    """Average absolute difference on 8x8 luma blocks judged flat in the first frame."""
    h,w=prev.shape
    if h%8 or w%8 or curr.shape!=prev.shape:
        raise ValueError('full 8x8 luma blocks required')
    tiles=prev.reshape(h//8,8,w//8,8)
    stable=tiles.std(axis=(1,3),dtype=np.float32)<=3.
    if not stable.any():return None
    delta=np.abs(curr.astype(np.int16)-prev).reshape(tiles.shape)
    return float(delta.mean(axis=(1,3))[stable].mean())
