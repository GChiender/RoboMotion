"""Isolate the carried oscillator in same-direction turns. No contact feedback."""
import sys
import numpy as np
from recovery_memory import grid, ROOT
from measure import tl
from pressure import RawTurn,DT,_smooth,TURNS
from settle import vertical_rate
from concurrent.futures import ProcessPoolExecutor

class Landing(RawTurn):
    variant='ankle'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if not self.motion_ticks or command[2]>=0:return u
        time=DT*self.motion_ticks*TURNS[-1][0]
        t=self.phase
        # Diagonal pair's established swing from 0.05 to 0.5.
        rate=_smooth((t-.05)/.225)*(1.-_smooth((t-.5)/.225))
        if self.variant.startswith('once'):rate*=1.-_smooth(time-1.)
        if self.variant.startswith('load'):rate*=1.-_smooth((t-.275)/.225)
        rule=self.variant.split('_')[-1]
        if not rate:return u
        for i in ([2,1]if rule in ('both','diagonal')else [2]):
            ix=i+8
            tau=u[ix,4]/u[ix,3]
            dt=DT*tau/(DT+tau)
            if rule in ('ankle','both','predict'):
                v=dq[ix]
                if rule=='predict':v=max(v,(u[ix,0]-q[ix])/(tau+DT))
                u[ix,0]-=rate*dt*max(v,0.)
            elif rule in ('z','diagonal'):
                s=np.s_[i:i+9:4]
                jac,v=vertical_rate(q,dq,omega,i)
                a=jac/u[s,3]
                u[s,0]-=rate*dt*min(v,0.)*a/max(jac@a,1.e-8)
            else:raise ValueError(rule)
        return u

def one(job):
    name,k=job
    original=grid.RawTurn
    try:
        grid.RawTurn=Landing
        Landing.variant=name
        return dict(variant=name,**grid.one((None,'landing',k)))
    finally:
        grid.RawTurn=original

def probe(path,workers,names,fn=one,keys=None):
    path.mkdir(exist_ok=False)
    if keys is None:
        keys=[('step',mu,-1.3,150,g,1,150)for mu in (.9,.7,.5)for g in (2,1,3,4,5)]
        keys+=[('step',.9,-1.3,n,g,1,150) for n in (151,155,159,161,163,166,170,173) for g in (2,3)]
    with ProcessPoolExecutor(workers)as p:
        for name in names:
            data=list(p.map(fn,[(name,k) for k in keys]))
            tl.table(path/(name+'.csv'),sorted(data,key=lambda r:-len(r)))
            valid=[r for r in data if r['status']=='ok']
            critical=data[0]
            print(name,len(valid),len(data),
                  *(round(critical.get(x,-1),3) for x in ('rl_early','rl_n','rl_20n','cycle_rl_n','cycle_rl_20n','cycle_all_n','error','peak_xy')),
                  *(round(max((abs(r[x])for r in valid),default=0),3) for x in ('rl_early','cycle_rl_n','cycle_rl_20n','cycle_all_n','error','peak_xy')),flush=True)
if __name__=='__main__':
    probe(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3:])
