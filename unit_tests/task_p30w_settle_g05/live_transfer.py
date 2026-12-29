"""Falsify re-entry rules, without changing the power-off trajectory."""
from carry import Live, study, straight,ROOT
from settle import Transfer
from suspension import balance
from core_v03.controller import DT, MID, YAW_CAP, _smooth, TURNS, Q_STAND
from reverse import SLEW
import sys
import numpy as np

class CarryGate(Live):
    method='hold-base'
    edge_speed=YAW_CAP-4*DT*SLEW
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        action,stance=self.method.split('-')
        start=self.gap and command[2]<-MID and self.previous_request<-MID and self.velocity[2]<=-self.edge_speed+1.e-9 and self.anchor and mode=='walk' and not any(command[:2]) and not any(self.velocity[:2])
        if start:
            if 'reset' in action:self.drift.fill(0.)
            if 'roll' in action:self.drift[0]=0.
            if 'side' in action:self.drift[1]=0.
            if 'rate' in action:self.scale=1.
            if 'lag' in action:
                self.angle=(self.angle-DT*TURNS[-1][0]*(1-np.sqrt(abs(self.velocity[2])/YAW_CAP)))%1
            if 'pi' in action:self.integral=0.
        if start or self.carried:
            return super().step(omega,gravity,q,dq,command,mode)
        return Transfer.step(self,omega,gravity,q,dq,command,mode)
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.carried and 'hold' in self.method:
            blend*=_smooth((self.carried-1)*DT*f)
        super()._balance(u,omega,gravity,q,dq,f,wz,theta,blend)
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.carried:
            action,stance=self.method.split('-')
            tau=(self.carried-1)*DT*TURNS[-1][0]
            share=1-_smooth(tau-1)
            if 'slow' in action: share*= _smooth(tau*2.)
            if 'late' in action: share*= _smooth(tau)
            if share:balance(u,omega,gravity,q,dq,stance,share)
        return u

def one(args):
    label,k=args
    CarryGate.method=label
    try:return dict(name=label,status='ok',**straight(k,CarryGate))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)

if __name__=='__main__':
    tests=sys.argv[2:] or ['hold-full','roll-full','reset-full','pi-full','lag-full','rate-full','hold-level','roll-level','late-full','slow-full','holdslow-full','holdlag-full']
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4)for n in (150,154,155,156,157,168,170,171,172)]
    study(ROOT/sys.argv[1],tests,keys,one)
