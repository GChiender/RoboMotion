"""Predeclare four-wheel raw-load ablations. No measured loads enter the feedback loop."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from contextlib import contextmanager
from firm_landing import Firm, STATIC_SHARE, LIVE
from core_v01.controller import REF, LIMBS
from core_v03.controller import TURNS,DT,_smooth
from measure import ROOT,sim,tl,straight
from review import check,close
from raw_review import inspect
from settle import vertical_rate

def jac(k,q,g):
    a=q[k]-REF[k]
    t,l=q[k+4],q[k+8]
    h=g[2]*np.cos(a)-g[1]*np.sin(a)
    return .16*((np.cos(t)-np.cos(t+l))*g[0]+(np.sin(t+l)-np.sin(t))*h)

def taper(t):
    return _smooth((t-.05)/.225)*(1.-_smooth((t-.5)/.45))

def reduce(k,u,q,dq,g,form,n):
    leg=[k+4,k+8]
    pos,vel,ff,p,d,cap=u[leg].T
    effort=ff+p*(pos-q[leg]-.002*dq[leg])+d*(vel-dq[leg])
    extension=effort[1]-.5*effort[0]
    tau=d[1]/p[1]
    surplus=extension-n*STATIC_SHARE*max(jac(k,q,g),.1)
    load=max(0.,surplus)/p[1]
    spring=max(0.,p[1]*(pos[1]-q[k+8])-.5*p[0]*(pos[0]-q[k+4])-n*STATIC_SHARE*max(jac(k,q,g),.1))/p[1]
    velocity=max(0.,dq[k+8],(u[k+8,0]-q[k+8])/(tau+DT))
    passive=DT*tau/(DT+tau)*velocity
    if form=='load':return load
    if form=='spring':return spring
    if form=='euler':return passive
    if form=='both':return max(load,passive)
    raise KeyError(form)

class Share(Firm):
    variant='load'
    feet=(1,)
    shares=2.
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.motion_ticks and command[2]<0 and self.entry_rate>=LIVE-1e-8:
            time=1-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1)
            if time>0:
                for k in self.feet:
                    phase=self.phase if k in (1,2) else (self.phase+.5)%1
                    u[k+8,0]-=time*taper(phase)*reduce(k,u,q,dq,gravity,self.variant,self.shares)
        return u

def per_wheel(normal,j):
    check(np.isfinite(normal).all() and normal.ndim==2 and normal.shape[1]==4 and np.min(normal)>=0 and len(normal)>=j*40+960,'missing wheel data')
    result={}
    for section,a in [('early',normal[j*40:j*40+960]),('whole',normal)]:
        for tag,v in zip(LIMBS,a.T,strict=True):
            k=section+'_'+tag
            result[k+'_n']=max(v)
            result[k+'_20n']=np.convolve(v,np.ones(40)/40,'valid').max()
            result[k+'_ns']=v.sum()*.0005
    return result

def build(label):
    if label=='firm':return Firm
    who,kind,n=label.split('_')
    return type('Check'+label,(Share,),dict(variant=kind,shares=int(n),feet={'FR':(1,),'other':(0,1,3)}[who]))

def simulate(job):
    label,k=job
    store={}
    old=sim.Recorder
    class Read(old):
        def finish(self):
            d=super().finish()
            store.update(d)
            return d
    try:
        sim.Recorder=Read
        row=inspect(k,build(label))
        if row['status']=='ok':
            row.update(per_wheel(store['normal'],k[3]+k[4]))
        return dict(label=label,**row)
    finally:
        sim.Recorder=old

def run(out,cases,workers):
    names=['firm']+['_'.join(k)for k in product(('FR','other'),('load','spring','both'),('1','2'))]+['FR_euler_2','other_euler_2']
    with ProcessPoolExecutor(workers)as pool:
        d=list(pool.map(simulate,product(names,cases)))
    tl.table(out,sorted(d,key=lambda x:-len(x)))
    for r in d:
        print(r['label'],r['status'],*[round(r[k],3) for k in ('cycle_rl_n','cycle_rl_20n','error','peak_xy','early_RL_n','early_RL_20n','early_FR_20n','early_FL_20n','early_RR_20n')if k in r])
if __name__=='__main__':
    run(ROOT/sys.argv[1],[('step',.9,-1.3,150,2,1,150)],int(sys.argv[2]))
