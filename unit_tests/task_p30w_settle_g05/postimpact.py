"""Bracket sudden loss of extension velocity with the held reference and zero joint rate."""
import sys
import numpy as np
import equalize as eq
from preload import STATIC_PAIR,load_adjust
from pressure import RawTurn,LIVE,DT,TURNS,_smooth
from swing_return import Landing
from measure import ROOT

class Hold(Landing):
    variant='once_predict'
    design='single_4_axialone'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.entry_rate<LIVE-1e-8 or not self.motion_ticks or command[2]>=0:
            return RawTurn._analytic(self,omega,gravity,q,dq,command,mode)
        how,count,axes=self.design.split('_')
        self.variant='predict' if how=='full' else 'once_predict'
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        t=self.phase
        gate=_smooth((t-.05)/.225)*(1.-_smooth((t-.5)/.225))
        if how!='full':gate*=1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)
        if gate:
            # Only change the set-point if commanded extension could
            # concentrate more than a static load share on one wheel.
            load_adjust(u,gravity,q,np.zeros(16),gate,axes,STATIC_PAIR*2/int(count))
        return u

if __name__=='__main__':
    eq.Pair=Hold
    names=sys.argv[3:]or [f'{a}_{c}_{b}'for c in (3,4,2)for a in ('first','full')for b in ('axialone','kneeone','axialtwo','kneetwo')]
    keys=[('step',.9,-1.3,n,g,1,150)for n in (150,155,160)for g in (2,3,4)]
    eq.run(ROOT/sys.argv[1],int(sys.argv[2]),names,keys=keys)
