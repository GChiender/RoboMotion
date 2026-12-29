"""Dissipation after a spin interrupted while the wheels still turn. Keep the cap independent."""
import sys,numpy as np
from still_return import Still
from carry import ROOT,study,straight
from settle import ROOM
from core_v03.controller import TRACK,ROLL,SIDE,MID,_smooth,LOW,DT
from reverse import yaw_rate

class Absorb(Still):
    policy='tick'
    law='resume'
    gain=0.
    kind='flat'
    def reset(self):
        super().reset()
        self.coasting=False
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if any(command) or mode!='stand':self.coasting=False
        elif self.carried:self.coasting=True
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.coasting and self.gain:
            rate=omega[2]
            v=abs(self.velocity[2])
            factor=1.
            if self.kind=='phase':factor=1-self.scale
            if self.kind=='late':factor=1-_smooth((v-MID)/MID)
            if self.kind=='small':factor=_smooth(v/MID)
            if self.kind=='early':factor=self.scale
            if self.kind=='load':factor=_smooth((abs(rate)-v)/MID)
            diff=SIDE*TRACK*ROLL*self.gain*factor*rate
            w=u[12:,1]
            available=max(0.,np.min(ROOM-np.sign(diff)*w))
            w+=np.sign(diff)*np.minimum(abs(diff),available)
        return u

def one(args):
    label,k=args
    Absorb.kind,s,Absorb.law=label.split('_')
    Absorb.gain=float(s)
    try:return dict(name=label,status='ok',**straight(k,Absorb))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)

if __name__=='__main__':
    labels=sys.argv[2:]or [a+'_'+str(b)+'_resume' for a in ('flat','phase','early','load')for b in (1.,3.,6.)]
    keys=[('step',mu,-1.3,n,g,1,150)for mu in (.9,.7,.5)for n,g in ((150,2),(155,2),(162,2),(168,2),(171,2),(150,1),(150,3),(170,3),(171,4))]
    study(ROOT/sys.argv[1],labels,keys,one)
