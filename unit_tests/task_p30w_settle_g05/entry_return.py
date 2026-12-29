"""Development ablation at entry. Do not infer a physical rest from a zero accepted rate."""
import sys
import numpy as np
from recovery_memory import run,grid,ROOT
from pressure import RawTurn,Transfer,DT,H,MID
from core_v03.odometry import rolling

class Entry(RawTurn):
    rule='parent'
    def reset(self):
        super().reset()
        self.passive=False
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if not z or mode!='walk':self.passive=False
        if self.gap and z<-MID and self.previous_request<-MID and abs(self.velocity[2])<1e-8:
            # Reuse the engineering stop thresholds on the observations only.
            v=rolling(omega,gravity,q,dq)
            ready=np.linalg.norm(omega)<.06 and np.linalg.norm(v)<.03
            self.passive=ready
        return super().step(omega,gravity,q,dq,command,mode)
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        if self.passive and self.active and not self.ramped:
            if self.rule in ('split','paced','profile'):
                self.rested=True
                self.profile='split' if self.rule!='paced' else 'paced'
            if self.rule=='active':
                self.rested=False
                self.profile='paced'
            return Transfer._analytic(self,omega,gravity,q,dq,command,mode)
        return super()._analytic(omega,gravity,q,dq,command,mode)
    def _catch(self,u,omega,gravity,q,dq):
        if not self.passive or self.rule=='profile':
            super()._catch(u,omega,gravity,q,dq)
        elif self.rule!='parent':
            self._guard(u,q,dq)
    def _balance(self,*args):
        if self.passive and self.rule!='profile':
            Transfer._balance(self,*args)
        else:
            super()._balance(*args)

def run_one(job):
    flavor,k=job
    old=grid.RawTurn
    try:
        Entry.rule=flavor
        grid.RawTurn=Entry
        return dict(flavor=flavor,**grid.one((None,'entry',k)))
    finally:
        grid.RawTurn=old
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3:],run_one)
