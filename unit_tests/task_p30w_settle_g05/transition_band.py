"""One high-speed re-entry criterion, and an amplitude taper into the regular brake."""
import sys,numpy as np
from memory import BlendSwitch
from carry import study,ROOT,straight
from core_v03.controller import DT,MID,LOW,YAW_CAP,_smooth,Q_STAND
from reverse import SLEW

class Band(BlendSwitch):
    strategy='pure-normal'
    threshold=YAW_CAP-4*SLEW*DT
    shape='shallow'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        last=self.velocity[2]
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if mode!='walk' or self.velocity[2]>=-2*MID or self.spin_mix!=1. or self.combined:return u
        a=self.anchor or abs(last)
        speed=abs(self.velocity[2])
        active=not command[2] and a>MID
        ratio=(1-_smooth((a-MID)/(YAW_CAP-MID))*(1-speed/a)) if active else min(1.,self.scale+.08)
        if not (active or self.carried and ratio<1.):return u
        end=self.threshold
        if self.shape=='shift':end=3*MID
        if self.shape=='half':end=YAW_CAP-3*DT*SLEW
        if self.shape=='fast':end=2*MID+DT*SLEW
        weight=_smooth((speed-2*MID)/(end-2*MID))
        if self.shape=='return' and self.carried:weight=1.
        correction=weight*(1/ratio-1)
        u[:12,0]+=correction*(u[:12,0]-Q_STAND[:12])
        u[12:,1]*=1+correction
        return u

def one(args):
    label,k=args
    Band.shape=label
    try:return dict(name=label,status='ok',**straight(k,Band))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    labels=sys.argv[2:] or ['shallow','fast','half','shift']
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4)for n in range(150,174)]+[('step',.9,-1.3,150,g,1,150)for g in range(1,46)if g not in (2,3,4)]
    study(ROOT/sys.argv[1],labels,keys,one)
