"""A continuing high-rate oscillation vs a restart, separated by remaining slew."""
import sys
from carry import Live,study,straight,ROOT
from reentry import Recover
from settle import Transfer
from core_v03.controller import MID,YAW_CAP,LOW,DT,TURNS,_smooth
import numpy as np

class BlendSwitch(Recover):
    gate='rate'
    def reset(self):
        super().reset()
        self.continue_gait=False
        self.adapt=None
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        pure=mode=='walk' and not any(command[:2]) and not any(self.velocity[:2])
        if not pure or z>=-MID:self.continue_gait=False;self.carried=0
        if self.gap and pure and z<-MID and self.previous_request<-MID:
            self.continue_gait=abs(self.velocity[2])>=self.threshold-1.e-9
        if self.continue_gait:return super().step(omega,gravity,q,dq,command,mode)
        return Transfer.step(self,omega,gravity,q,dq,command,mode)

def run(args):
    label,k=args
    BlendSwitch.strategy,number,BlendSwitch.law=label.split('_')
    BlendSwitch.threshold=float(number)
    try:return dict(name=label,status='ok',**straight(k,BlendSwitch))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    names=[x+'_0.9_resume'for x in ('all-full','stride-full','all-normal','stride-normal','pure-normal')]
    keys=[('step',mu,-1.3,150,g,1,150) for mu in (.9,.7,.5)for g in (2,1,*range(3,17),21,31,45)]
    study(ROOT/sys.argv[1],names,keys,run)
