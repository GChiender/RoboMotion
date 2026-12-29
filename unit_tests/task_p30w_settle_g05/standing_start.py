"""Re-entry after the accepted-rate ramp has ended vs resuming before it ends."""
from balance_cold import Balanced,analyze,ROOT,CASES,inspect
from stress_spin import Stress,balance
from core_v03.controller import DT,MID,FORE,Q_STAND,_smooth
import numpy as np,sys

class Cold(Balanced):
    restart='stock'
    preserve=0.
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.edge and self.active and not self.ramped:
            self.ended=abs(self.velocity[2])<1e-8
        t=self.restart
        if self.active and not self.ramped and self.ended:
            if t in ('split','wave'):self.profile='split'
            if t in ('split','settled'):self.rested=True
            if t in ('pace','wave'):self.rested=False
            if t in ('pace','settled'):self.profile='paced'
            if t in ('ordinary','standard'):
                self.active=False
                if t=='standard':self.profile='raw';self.restarting=False
        u=Stress._analytic(self,omega,gravity,q,dq,command,mode)
        if self.active and not self.ramped and self.ended:
            if t=='straight':
                u[:4,0]-=(1.-_smooth(self.age))*(FORE@(u[:4,0]-Q_STAND[:4]))*FORE/4.
            if t in ('lead','level','pitch'):
                balance(u,omega,gravity,q,dq,t,1.-_smooth(self.age))
        return u
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.active and not self.ramped:
            mode=self.leak
            if mode=='renew':self.drift.fill(0.)
            if mode=='swing'and not self.ended:self.drift.fill(0.)
            if mode=='coast'and self.ended:self.drift.fill(0.)
            if mode=='soft':blend*=_smooth(self.age-1.)
            if mode=='free':blend*=1.-_smooth(self.age-1.)
        Stress._balance(self,u,omega,gravity,q,dq,f,wz,theta,blend)
def one(job):
    label,k=job
    Cold.restart,Cold.leak=label.split('-')
    return dict(label=label,**inspect(k,Cold))
if __name__=='__main__':
    labels=sys.argv[2:]or [a+'-'+b for b in ('swing','renew') for a in ('stock','ordinary','standard','wave','pace','split','settled','straight','pitch','level','lead')]
    keys=[('step',.9,-1.3,n,g,1,150)for n,g in CASES if g>=5]+[('step',.9,-1.3,n,g,1,150)for n,g in ((150,5),(156,9),(157,12),(160,9),(163,17),(164,8),(167,5),(168,5))]
    analyze(ROOT/sys.argv[1],labels,keys,11,one)
