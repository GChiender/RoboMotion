"""Share an impending FR and RL landing using the measured wheel geometries."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys
from measure import ROOT,tl,sim
from pressure import RawTurn, DT,TURNS,_smooth,LIVE
from core_v01.controller import SIDE,FORE,REF,WHEEL_RADIUS
from swing_return import Landing
import pressure_grid as grid

def reach(q,g):
    a,t,k=np.asarray(q)[:12].reshape(3,4)
    c=np.cos(a-REF);s=np.sin(a-REF)
    x=FORE*.3015-.32*(np.sin(t)+np.sin(t+k));y=.21279*SIDE;z=-.32*(np.cos(t)+np.cos(t+k))
    gy=c*g[1]+s*g[2];gz=-s*g[1]+c*g[2]
    h=x*g[0]+(y*c-z*s+SIDE*.067)*g[1]+(y*s+z*c)*g[2]+WHEEL_RADIUS*np.sqrt(np.maximum(0,1-gy*gy))+.0225*abs(gy)
    J=.16*((np.cos(t)-np.cos(t+k))*g[0]+gz*(np.sin(t+k)-np.sin(t)))
    return h,J

class Pair(Landing):
    variant='predict'
    design='mean'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.entry_rate<LIVE-1e-8 or not self.motion_ticks or command[2]>=0:
            return RawTurn._analytic(self,omega,gravity,q,dq,command,mode)
        if self.design.startswith('only'):
            u=RawTurn._analytic(self,omega,gravity,q,dq,command,mode)
        else:u=super()._analytic(omega,gravity,q,dq,command,mode)
        what=self.design.split('_')[-1]
        t=self.phase
        gain=_smooth((t-.275)/.225)*(1.-_smooth((t-.5)/.225))
        if self.design.startswith('first'):
            gain*=1.-_smooth(self.motion_ticks*DT*TURNS[-1][0]-1.)
        if gain:
            h,J=reach(q,gravity)
            if self.design.startswith('target'):h=reach(u[:12,0],gravity)[0]
            if self.design.startswith('preview'): h=reach(q+DT*dq,gravity)[0]
            if self.design.startswith('compliant'):
                gain*=DT/(DT+u[10,4]/u[10,3])
            diff=h[2]-h[1]
            if what=='mean':ref=(diff*.5,-diff*.5)
            elif what=='extend':ref=(diff,0.)
            elif what=='reduce':ref=(0.,-diff)
            else:raise ValueError(what)
            for i,m in zip((1,2),ref):
                dq0=gain*np.clip(m/max(.1,J[i]),-.16,.16)
                u[8+i,0]+=dq0;u[4+i,0]-=.5*dq0
        return u

def inspect(job):
    label,k=job
    original=grid.RawTurn
    old=sim.Recorder
    class Peak(old):
        def finish(self):
            data=super().finish()
            a=k[3]+k[4]
            l=data['normal'][40*a:40*a+960]
            Peak.rl_avg=np.convolve(l[:,2],np.ones(40)/40,'valid').max()
            Peak.ramp_load=l.max()
            return data
    try:
        sim.Recorder=Peak
        Pair.design=label
        grid.RawTurn=Pair
        r=grid.one((None,'equalize',k))
        return dict(label=label,rl_avg=getattr(Peak,'rl_avg',None),early_all=getattr(Peak,'ramp_load',None),**r)
    finally:
        grid.RawTurn=original
        sim.Recorder=old

def run(path,workers,names,fn=inspect,keys=None):
    path.mkdir(parents=True,exist_ok=False)
    if keys is None:keys=[('step',mu,-1.3,n,g,1,150) for mu in (.9,.5,.7) for n in (150,156,160,168)for g in (2,3)]
    with ProcessPoolExecutor(workers)as p:
        for a in names:
            d=list(p.map(fn,[(a,k)for k in keys]))
            tl.table(path/(a+'.csv'),sorted(d,key=lambda r:-len(r)))
            r=d[0]
            v=[r for r in d if r['status']=='ok']
            print(a,len(v),len(d),*[round(r.get(n,-1)or -1,3)for n in ('rl_early','rl_avg','early_all','rl_n','rl_20n','cycle_all_n','error','peak_xy')],
                  *(round(max([abs(r[k])for r in v],default=0),3)for k in ('cycle_rl_n','cycle_rl_20n','cycle_all_n','error','peak_xy')),flush=True)
if __name__=='__main__':
    labels=sys.argv[3:]or [a+'_'+b for a in ('current','only','first','compliant','target','preview')for b in ('mean','extend','reduce')]
    run(ROOT/sys.argv[1],int(sys.argv[2]),labels)
