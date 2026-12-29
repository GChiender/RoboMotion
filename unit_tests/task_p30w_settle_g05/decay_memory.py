"""Ablations with a finite memory under the same guard and command sequence."""
import sys
import numpy as np
from recovery_memory import run,grid,ROOT
from pressure import RawTurn,Transfer,DT,H,DT,_smooth

class Decay(RawTurn):
    rule='swing'
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.active and not self.ramped:
            # Fade only when the posture intervention has ended.
            if self.age<=2:
                self.drift.fill(0.)
            else:
                speed=np.sqrt(9.81/H)
                if self.rule in ('swing','all','consensus'):
                    speed=f
                elif self.rule=='double':
                    speed=2*f
                elif self.rule=='full':
                    speed=0.0
                if self.rule=='consensus':
                    from observe_lag import align,predicted
                    h0,v0=predicted(*align(omega,gravity,q,dq,'joint_time'))
                    h1,v1=predicted(*align(omega,gravity,q,dq,'current'))
                    if not np.array_equal(h0,h1) or v0[0]*v1[0]<0.:
                        self.drift[0]=0.
                self.drift[0]*=np.exp(-speed*DT)
                if self.rule!='all':
                    self.drift[1]=0.
                else:
                    self.drift[1]*=np.exp(-speed*DT)
        Transfer._balance(self,u,omega,gravity,q,dq,f,wz,theta,blend)
def run_one(job):
    flavor,k=job
    old=grid.RawTurn
    try:
        Decay.rule=flavor
        grid.RawTurn=Decay
        return dict(flavor=flavor,**grid.one((None,'finite',k)))
    finally:
        grid.RawTurn=old
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3:],run_one)
