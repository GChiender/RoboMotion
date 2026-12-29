"""Preview the second (fast) mixture as well as the slow command, before either guard."""
from terminal_hip import Center,Approaching,ROOT,compare,extend,trial
from settle import allocate,ROOM
from core_v03.controller import SIDE,DT,MID,YAW_CAP,_smooth,ROLL,TRACK,TURNS,split,harmonics
from time_band import problem
import numpy as np,sys

class Fused:
    def reset(self):
        super().reset()
        self.fast_projections=0
        self.fast_demand=0.
        self.fast_prediction=0.
    def _slow(self,u,wz,vx,request,f,err,handover,legs,wheels):
        gain=min(_smooth((abs(wz)-MID)/(YAW_CAP-MID))*self.turn_share,handover)
        super()._slow(u,wz,vx,request,f,err,handover,legs,wheels)
        if not gain or not wheels or vx or self.spin_mix!=1. or self.combined:return
        w=TURNS[self.origin][1]
        theta=(self.angle-DT*f)%1.
        pi=self.integral*np.exp(-DT*self.decay[self.origin]*gain*self.spin_mix)
        target=w[0,12:]+harmonics(w,theta)[12:]-split(w)*SIDE*TRACK*(3*err+1.8*pi)*ROLL
        before=u[12:,1]
        estimate=before+gain*(target-before)
        self.fast_demand=max(self.fast_demand,abs(estimate).max())
        if max(abs(estimate))>ROOM:
            fused=allocate(estimate)
            if gain>=1.:raise ValueError('no wheel margin')
            prior=(fused-gain*target)/(1.-gain)
            if np.max(abs(prior))>ROOM+1.e-10:raise ValueError('wheel allocation infeasible')
            before[:]=prior
            self.fast_projections+=1
        self.fast_prediction=max(self.fast_prediction,max(abs(before+gain*(target-before))))
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.spin_mix==1. and not self.combined:
            assert np.max(abs(u[12:,1]))<=ROOM+1.e-9
        super()._balance(u,omega,gravity,q,dq,f,wz,theta,blend)
class Combined(Fused,Center):pass

def one(job):
    arg,k=job
    Combined.formula,step,Approaching.taper=arg.split('_')
    Combined.onset=Approaching.ceiling-int(step)*5.*DT
    d=trial(k,Combined,Approaching)
    return dict(config=arg,issue=int(problem(d)),**d)

if __name__=='__main__':
    tests=sys.argv[2:] or ['time_0_base','half_0_base','capped_0_base','time_1_base','state_1_base','time_0_half','half_0_half']
    compare(ROOT/sys.argv[1],extend(),tests,one,9)
