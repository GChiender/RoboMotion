"""Offline perturbations of the SR9 trunk COM in body coordinates."""
from s2r_frameguard.motion import FIT, FIELDS

LEVELS = (0, -1, 1, -2, 2, -4, 4, -6, 6, -8, 8, -10, 10, -12, 12, -16, 16)
SCORES = FIELDS + ('brake_abs',)

import numpy as np

def rank(rows):
    table = {(r['clip'], r['mm']):r for r in rows}
    expected = {(c,k) for c in FIT for k in LEVELS}
    if len(rows)!=len(expected) or set(table)!=expected:
        raise ValueError('expected one complete C turn grid per direction')
    results=[]
    for mm in LEVELS:
        costs=[]
        feasible=True
        for c in FIT:
            candidate, baseline=table[c,mm], table[c,0]
            a,b=np.array([[row[k] for k in SCORES] for row in (candidate,baseline)],float)
            lags=np.array([candidate['on_ms'],baseline['on_ms']],float)
            if not np.isfinite([a,b]).all() or (a<0).any() or (b<=0).any() or not np.isfinite(lags).all():
                raise ValueError('incomplete score')
            if abs(lags[0])>abs(lags[1]):
                feasible=False
            costs.append(a/b)
        results.append(dict(mm=mm, eligible=feasible, score=float(np.mean(costs)),
                          left=np.mean(costs[0]), right=np.mean(costs[1]),
                          **dict(zip(SCORES,np.mean(costs,axis=0)))))
    return sorted(results,key=lambda r:(not r['eligible'],r['score'],abs(r['mm']),r['mm']))

def brake(t, wheels, release):
    if (t.ndim!=1 or t.dtype.kind!='i' or wheels.shape!=(len(t),4,6)
            or len(t)<2 or not t[0]<release<=t[-1] or np.any(np.diff(t)<=0)
            or np.any(np.diff(t)>4_000_000) or not np.isfinite(wheels).all()):
        raise ValueError('MIT clock or packet')
    drive=(wheels[:,:,4]==3).all(1)
    hold=(wheels[:,:,4]==5).all(1)&(wheels[:,:,1]==0).all(1)
    matches=np.flatnonzero((t[1:]>=release)&drive[:-1]&hold[1:])
    if len(matches)!=1:
        raise ValueError('expected one simultaneous MIT switch')
    return int(t[1+matches[0]])

def arc(t,xyzw,bounds):
    from s2r import yaw
    if (t.ndim!=1 or len(t)<2 or len(xyzw)!=len(t) or len(bounds)<2
        or np.any(np.diff(t)<=0) or np.any(np.diff(bounds)<=0)
        or bounds[0]<t[0] or bounds[-1]>t[-1]):
        raise ValueError('ordered samples bracketing every endpoint required')
    return np.degrees(np.diff(np.interp(bounds-t[0],t-t[0],yaw(xyzw))))
