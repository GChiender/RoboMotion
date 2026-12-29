"""Separate torso, stride and wheel feedback during a brake before an immediate restart."""
from core_v03.controller import DT,SIDE,FORE,MID,LOW,YAW_CAP,Q_STAND,TURNS,_smooth
from carry import Live,ROOT,straight,study
from suspension import balance
from itertools import product
import sys

class Recover(Live):
    strategy='pure-normal'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        ch,shape=self.strategy.split('-')
        last=self.velocity[2]
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if mode=='walk' and self.velocity[2]<-MID and self.spin_mix==1. and not self.combined:
            speed=abs(self.velocity[2])
            a=self.anchor or abs(last)
            braking=not command[2] and a>MID
            ratio=(1-_smooth((a-MID)/(YAW_CAP-MID))*(1-speed/a)) if braking else min(1.,self.scale+.08)
            if shape=='restore' and not self.carried:return u
            if shape=='brake' and not braking:return u
            if braking or self.carried and ratio<1.:
                weight=_smooth((speed-MID)/(YAW_CAP-MID))
                if shape=='full':weight=_smooth((speed-MID)/MID)
                extra=weight*(1/ratio-1)
                if ch in ('stride','all','hips','pitch'):
                    k={'stride':slice(12),'all':slice(12),'hips':slice(4),'pitch':slice(4,12)}[ch]
                    u[k,0]+=extra*(u[k,0]-Q_STAND[k])
                if ch in ('all','wheels'):u[12:,1]*=1+extra
        return u

def run(args):
    label,k=args
    Recover.strategy=label
    try:return dict(name=label,status='ok',**straight(k,Recover))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    names=[f'{s}-{t}' for s in ('stride','hips','pitch','wheels','all')for t in ('normal','full','restore','brake')]
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4)for n in (150,155,156,162,168,170,171,172)]
    study(ROOT/sys.argv[1],names,keys,run)
