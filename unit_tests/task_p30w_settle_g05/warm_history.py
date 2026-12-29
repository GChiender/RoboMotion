"""Reset feedback parts separately, not the physical state or clock."""
import sys
from carry import Live,ROOT,straight,study
from settle import Transfer
from core_v03.controller import MID,LOW,DT,TURNS,_smooth

class Memory(Live):
    style_name='none'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        fast=bool(self.gap and mode=='walk' and command[2]<-MID and self.previous_request<-MID and self.velocity[2]<-MID and self.anchor)
        if fast:
            if 'pi' in self.style_name:self.integral=0.
            if 'drift' in self.style_name:self.drift.fill(0.)
            if 'roll' in self.style_name:self.drift[0]=0.
            if 'side' in self.style_name:self.drift[1]=0.
            if 'harm' in self.style_name:self.ripple.fill(0.)
            if 'scale' in self.style_name:self.scale=1.
        return super().step(omega,gravity,q,dq,command,mode)
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.carried:
            if 'damp' in self.style_name:
                self.drift*=1.-DT*f
            if 'leak' in self.style_name:
                self.drift[0]*=1.-DT*f
            if 'lateral' in self.style_name:
                self.drift[1]*=1.-DT*f
            if 'hold' in self.style_name:
                blend*=_smooth((self.carried-1)*DT*f)
        super()._balance(u,omega,gravity,q,dq,f,wz,theta,blend)

def run(args):
    label,k=args
    Memory.style_name=label
    try:return dict(name=label,status='ok',**straight(k,Memory))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    names='none pi drift side roll scale harm pi_harm pi_harm_drift drift_harm damp leak lateral hold'.split()
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4)for n in (150,155,156,162,168,170,171,172)]
    study(ROOT/sys.argv[1],names,keys,run)
