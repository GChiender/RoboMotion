"""Control the roll/pitch impedance throughout re-entry and measure causal drift feedback."""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from stress_spin import Stress,balance
from raw_review import ROOT,inspect,tl
from tipping import CASES
from core_v03.controller import DT,MID,TURNS,_smooth
from core_v03.settling import hip_reference
from core_v03.continuous import project_calf
import numpy as np

class Balanced(Stress):
    option='base'
    leak='keep'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.active and not self.ramped:
            freq=TURNS[-1][0]
            if self.stationary:balance(u,omega,gravity,q,dq,'tick',_smooth(self.age-1.)-1.)
            balance(u,omega,gravity,q,dq,self.option,1.)
        return u
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.active and not self.ramped:
            if 'off' in self.leak:blend=0.
            if 'both' in self.leak:self.drift*=1.-DT*f
            if 'forward' in self.leak:self.drift[0]*=1.-DT*f
            if 'zero' in self.leak:self.drift[0]=0.
            if 'limit' in self.leak:self.drift[0]=np.clip(self.drift[0],-.08,.08)
            if 'reset' in self.leak:self.drift.fill(0.)
        super()._balance(u,omega,gravity,q,dq,f,wz,theta,blend)
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.active and not self.ramped and 'guard' in self.leak:
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        return u

def one(args):
    label,k=args
    Balanced.option,Balanced.leak=label.split('-')
    return dict(label=label,**inspect(k,Balanced))

def analyze(dest,labels,keys,workers=10,fn=one):
    with ProcessPoolExecutor(workers)as p:
        data=[]
        for name in labels:
            rr=list(p.map(fn,[(name,key)for key in keys]))
            good=[r for r in rr if r['status']=='ok']
            print(name,len(good),'/',len(rr),'limit',sum(r['status']=='limit_or_stop' for r in rr),*[round(max(abs(r[k])for r in good),3)for k in ('rl_n','rl_20n','all_n','error','wz','peak_xy')]if good else [],flush=True)
            data.extend(rr)
    tl.table(dest,sorted(data,key=lambda r:r['status']!='ok'))
if __name__=='__main__':
    names=sys.argv[2:]or [t+'-keep'for t in ('base','pitch','roll','imp','tick','damper','level','full','half','pd','lead')]+['base-'+v for v in ('off','both','forward','zero','limit','reset','guard')]
    keys=[('step',.9,-1.3,n,g,1,150)for n,g in CASES if g>=5]+[('step',.9,-1.3,n,g,1,150) for n,g in ((150,5),(156,9),(157,12),(160,9),(163,17),(164,8),(167,5),(168,5))]
    analyze(ROOT/sys.argv[1],names,keys)
