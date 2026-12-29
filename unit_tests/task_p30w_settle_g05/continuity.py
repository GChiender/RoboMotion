"""Brake amplitude envelopes derived from the two yaw rates. Pure simulations."""
import sys
import numpy as np
from memory import BlendSwitch
from carry import study,ROOT,straight
from core_v03.controller import DT, MID, LOW, YAW_CAP, _smooth, Q_STAND
from reverse import SLEW

class Preserve(BlendSwitch):
    strategy='pure-normal'
    threshold=YAW_CAP-4*SLEW*DT
    approach='leg-shift'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        limb,envelope=self.approach.split('-')
        last=self.velocity[2]
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if mode!='walk' or self.velocity[2]>=-MID or self.spin_mix!=1. or self.combined:return u
        a=self.anchor or abs(last)
        speed=abs(self.velocity[2])
        active=not command[2] and a>MID
        ratio=(1-_smooth((a-MID)/(YAW_CAP-MID))*(1-speed/a)) if active else min(1.,self.scale+.08)
        if not (active or self.carried and ratio<1.):return u
        if envelope=='half':weight=_smooth((speed-MID)/MID)*.5
        if envelope=='shift':weight=_smooth((speed-2*MID)/MID)
        if envelope=='linear':weight=(speed-MID)/(YAW_CAP-MID)
        if envelope=='retract':weight=_smooth((speed-MID)/(YAW_CAP-2*MID))
        if envelope=='coast':weight=_smooth((speed-MID)/MID)
        if envelope=='high':weight=_smooth((speed-2*MID)/(YAW_CAP-2*MID))
        correction=weight*(1/ratio-1)
        k=slice(4,12) if limb=='pitch' else slice(12)
        u[k,0]+=correction*(u[k,0]-Q_STAND[k])
        if limb=='all':u[12:,1]*=1+correction
        return u

def one(args):
    label,k=args
    Preserve.approach=label
    try:return dict(name=label,status='ok',**straight(k,Preserve))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    labels=[a+'-'+b for a in ('leg','all')for b in ('shift','linear','half','high','retract')]+['pitch-coast','pitch-shift']
    if len(sys.argv)>2:labels=sys.argv[2:]
    keys=[('step',.9,-1.3,n,g,1,150)for g in (2,3,4)for n in (150,154,155,157,168,169,170,171,172)]+[('step',.9,-1.3,150,g,1,150)for g in [5,8,11,13,16,19,20,21,26,31,40]]
    study(ROOT/sys.argv[1],labels,keys,one)
