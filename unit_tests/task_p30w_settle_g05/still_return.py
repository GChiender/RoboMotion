"""Cold-start waveform when accepted yaw is already zero. No change to velocity or plant."""
from carry import ROOT,straight,study
from transition_band import Band
import numpy as np,sys
from core_v03.controller import MID,_smooth,LOW,DT,TURNS
from suspension import balance

class Still(Band):
    shape='half'
    policy='old'
    def reset(self):
        super().reset()
        self.stationary=False
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.edge:
            self.stationary=self.active and not self.ramped and abs(self.velocity[2])<1.e-8
        if self.active and self.stationary:
            how=self.policy
            if how=='pace':self.profile='paced';self.rested=False
            if how=='split':self.profile='split';self.rested=True
            if how=='wave':self.profile='split';self.rested=False
            if how=='slow':self.profile='paced';self.rested=True
            if how=='base':self.active=False
            if how=='air':self.in_brake=True
            if how=='settled':self.in_brake=False
            if how=='coast':self.rested=False
            if how=='stock':self.profile='raw'
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.active and self.stationary and self.policy in ('level','lead','full','pd','tick','imp'):
            balance(u,omega,gravity,q,dq,self.policy,1.-_smooth(self.age-1))
        return u

def one(args):
    label,k=args
    Still.policy=label
    try:return dict(name=label,status='ok',**straight(k,Still))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    labels=sys.argv[2:]or 'pace split wave slow base air settled coast stock level lead full pd tick imp'.split()
    keys=[('step',.9,-1.3,150,g,1,150)for g in (24,25,26,27,28,29,30,31,32,37,45,13,17,22)]
    study(ROOT/sys.argv[1],labels,keys,one)
