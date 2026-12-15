"""Retain the original absolute first edge. Do not match a later edge of the desired sign."""
import numpy as np
from s2r_station.timing_math import response,MS

def opening(t,dq,on,end):
    event=response(t,abs(dq),on,end,4*MS)
    if event['status']!='observed':return event
    k=t.searchsorted(event['first_ns'])
    signs=np.sign(dq[k:k+3]).astype(int)
    event["first_sign"]=int(signs[0])
    event["direction"]=int(signs[0]) if (signs==signs[0]).all() else 0
    event["triplet"]=tuple(float(x) for x in dq[k:k+3])
    return event

def phase(event,bracket):
    if event['confirm_ns']<=bracket[0]:return 'hold'
    if event['previous_ns']>=bracket[1]:return 'walk'
    return 'ambiguous'

def mode(t,kd,on,off,gap):
    if kd.shape!=(len(t),4) or not np.all(kd==kd[:,0:1]):raise ValueError('asynchronous')
    i=t.searchsorted(on)-1
    j=t.searchsorted(off)
    x=kd[i:j,0]
    intervals=np.diff(t[i:j])
    if (i<0 or j==len(t) or len(x)<2 or x[0]!=5 or x[-1]!=3 or
        not np.isin(x,(5,3)).all() or np.count_nonzero(np.diff(x))!=1 or
        intervals.min()<=0 or intervals.max()>gap):raise ValueError('mode sequence')
    k=i+np.flatnonzero(x==3)[0]
    return int(t[k-1]),int(t[k])

def assess(left,right,real,sim,native,quiet):
    lo=right['previous_ns']-left['first_ns']
    hi=right['first_ns']-left['previous_ns']
    within=lo>=-4*MS and hi<=4*MS
    ta=phase(left,real)
    tb=phase(right,sim)
    tc=phase(right,native)
    same_phase=ta==tb==tc and ta!='ambiguous'
    same_sign=left['direction']==right['direction']!=0
    status='within' if within else 'outside' if hi< -4*MS or lo>4*MS else 'uncertain'
    return dict(delta_ns=int(right['first_ns']-left['first_ns']),lo_ns=int(lo),hi_ns=int(hi),screen4=status,
         first_sign_match=int(left['first_sign']==right['first_sign']),stable_sign_match=int(same_sign),
         real_phase=ta,sim_phase=tb,native_phase=tc,mode_match=int(same_phase),
         quiet=int(quiet),eligible=int(quiet and same_phase and same_sign),
         strict=int(within and quiet and same_phase and same_sign))

def align(rows,models,labels):
    mapping={(r['clip'],r['axis'],r['arm']):r for r in rows}
    if len(rows)!=len(mapping) or set(mapping)!={(k,a,p) for k,a in labels for p in models}:
        raise ValueError('missing or duplicated trial')
    keys=set()
    for k,a in labels:
        samples=[mapping[k,a,p] for p in models]
        if len({(x['real_first_ns'],x['real_direction']) for x in samples})!=1:
            raise ValueError('measured edge changed between trials')
        if all(d['eligible'] for d in samples):keys.add((k,a))
    return keys
