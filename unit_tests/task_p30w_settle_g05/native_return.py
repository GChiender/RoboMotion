"""Raw single-direction stress control. Not a speed-limited or deployment interface."""
import sys
import numpy as np
from bilateral import grid, grid_for
from firm_landing import Firm,LIVE
from pressure import H
from core_v03.controller import DT,MID,TURNS,_smooth
from measure import ROOT

class Native(Firm):
    """Retain native calibration and the entire physical history on a left return."""
    def reset(self):
        super().reset()
        self.left_count=0

    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if np.shape(command)!=(3,) or not np.isfinite(command).all() or any(command[:2]):
            raise ValueError('pure spin only')
        z=command[2]
        if mode!='walk' or z<=0:self.left_count=0
        elif self.gap and z>MID and self.previous_request>MID:
            # Advance from neutral reference in the band between full running
            # and a stopped request. Never overwrite the actual accepted speed.
            if 1e-8<self.velocity[2]<LIVE-1e-8:self._clock_reset()
            self.left_count=1
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.left_count:
            elapsed=self.left_count*DT*TURNS[1][0]
            self.left_count+=1
            fade=1.-_smooth(elapsed-1.)
            # Half the roll-angle and pendulum-rate error, tapered over stride 2.
            u[:4,0]+=.5*fade*(-gravity[1]+omega[0]*np.sqrt(H/9.81))
            self._guard(u,q,dq)
        return u

if __name__=='__main__':
    grid.inputs=grid_for
    grid.RawTurn=Native
    grid.run(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]))
