"""Observe one entry, carry position corrections only when the estimated chassis is at rest."""
import sys
import numpy as np
from recovery_memory import run,grid,ROOT
from pressure import RawTurn,Transfer,DT,H,MID,LOW,_smooth,TRACK,yaw_rate,DELAY,differential
from core_v03.odometry import rolling

def confidence(omega,gravity,q,dq):
    v=rolling(omega,gravity,q,dq)
    # Transition around the existing quiet thresholds. Upper limit at
    # one slow turn, or its local rolling velocity, whichever binds first.
    pitch=(np.linalg.norm(omega)-.06)/(LOW-.06)
    speed=(np.linalg.norm(v)-.03)/(LOW*TRACK-.03)
    return 1.-_smooth(max(pitch,speed))

class Assist(RawTurn):
    rule='wheel'
    def reset(self):
        super().reset()
        self.reserve=self.pose_error=0.
        self.past=None
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if not z or mode!='walk':
            self.reserve=self.pose_error=0.
            self.past=None
        if self.gap and z<-MID and self.previous_request<-MID and abs(self.velocity[2])<1e-8:
            self.reserve=confidence(omega,gravity,q,dq)
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.reserve and self.active and self.stationary and not self.ramped and self.rule in ('turn','linked','both','locked','slow'):
            # Terminal tail of a constant-rate ramp from rest balances the input ramp.
            o=yaw_rate(omega,gravity)
            if self.past is not None:
                prev,v=self.past
                self.pose_error+=DT*(v-.5*(o+prev))-DELAY*(o-prev)
            self.past=o,self.velocity[2]
            gate=_smooth(self.age-2.)*self.reserve
            differential(u,-1.8*gate*self.pose_error)
        return u
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.active and not self.ramped:
            if self.rule=='turn':
                self.drift.fill(0)
            else:
                gate=self.reserve*_smooth(self.age-1.)
                if self.rule in ('slow','late'):gate=self.reserve*_smooth(self.age-2.)
                if self.rule in ('brisk','both'):gate=self.reserve*_smooth(self.age)
                self.drift[0]*=gate
                self.drift[1]*=gate if self.rule=='locked' else 0.
        Transfer._balance(self,u,omega,gravity,q,dq,f,wz,theta,blend)
def run_one(job):
    flavor,k=job
    old=grid.RawTurn
    try:
        Assist.rule=flavor
        grid.RawTurn=Assist
        return dict(flavor=flavor,**grid.one((None,'assist',k)))
    finally:
        grid.RawTurn=old
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3:],run_one)
