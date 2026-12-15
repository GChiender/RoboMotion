"""Effort-field markers, independent of wheel-velocity and contact timing."""
import numpy as np
from .axle_roll import NEED,s,q

def interval(t,old,new,measured,threshold,sim):
    NEED(len(t)>=4 and (np.diff(t)>0).all() and np.max(np.diff(t))<=4 and
         t[0]>0 and t[-1]<=14 and np.isfinite([t,old,new,measured]).all()
         and np.isfinite(sim) and sim>=0 and threshold>0,'time support')
    gap=abs(old-new)
    before=(gap>=threshold)&(abs(old-measured)<=.35*gap)
    after=(gap>=threshold)&(abs(new-measured)<=.35*gap)
    a=np.flatnonzero(before)
    b=np.flatnonzero(after)
    row=dict(status='unknown',left_ms=None,right_ms=None,injected_ms=sim,closest_ms=None,
             farthest_ms=None,pattern=''.join('o'if x else 'n'if y else '-' for x,y in zip(before,after)))
    if len(a)<2 or len(b)<2 or a[-1]>=b[0]or a[-1]!=a[-2]+1 or b[0]!=b[1]-1:return row
    l=t[a[-1]];u=t[b[0]]
    if u-l>4:return row
    near=max(0.,l-sim,sim-u)
    far=max(abs(l-sim),abs(u-sim))
    row.update(status='within' if far<=4 else 'outside' if near>4 else 'uncertain',
               left_ms=l,right_ms=u,closest_ms=near,farthest_ms=far)
    return row

def classify(k,r,z):
    t=r['state_ns']/q.MS
    ix=t<=14
    x=r['state'][ix]
    def expect(cmd):
        return s.c.report(np.broadcast_to(cmd,(len(x),16,6)),x)
    old=expect(r['prev']);new=expect(r['ref'][0])
    pulse=z['m57_tape']
    for j,name in enumerate(z['axes']):
        matches=(abs(pulse[:40,j]-r['ref'][0,j])<=s.TOL).all(axis=1)
        NEED(matches.any() and matches[z['lag'][j]:].all(),'MIT')
        delay=z['lag'][j]/2
        minimum=2 if j<12 else .5
        for scale in (.5,1.,2.):
            row=interval(t[ix],old[:,j],new[:,j],x[:,j,2],minimum*scale,delay)
            yield dict(case=k,axis=name,scale=scale,minimum_Nm=minimum*scale,**row)
