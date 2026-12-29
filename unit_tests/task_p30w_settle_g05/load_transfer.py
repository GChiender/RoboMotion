"""Residual velocity feedback when a raw spin is interrupted before the legs rest."""
import sys
import numpy as np
from residual_pose import Intermediate,ROOT,inspect,analyze,CASES,DT,MID,SIDE,FORE,TRACK,ROLL,Q_STAND,_smooth,hip_reference,project_calf,differential
from stress_spin import ROOM
from raw_review import compare
from core_v01.controller import REF

class ApproachRest(Intermediate):
    damping='none'
    control='yaw'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.trailing and mode=='walk' and abs(self.velocity[2])<.9-1e-8:
            side=SIDE@(q[:4]-Q_STAND[:4])/4.
            z=1.-_smooth((abs(self.velocity[2])-MID)/(.9-MID))
            style=self.control.split('+')
            if 'yaw' in style:differential(u,3.*z*omega[2])
            if 'damp' in style:differential(u,6.*z*min(0.,omega[2]-self.velocity[2]))
            h=.447
            freq=np.sqrt(9.81/h)
            for v in style:
                if v in ('pd','velocity','position','negative','half'):
                    y=0. if v=='position' else omega[1]
                    x=0. if v=='velocity' else gravity[0]
                    s={'negative':-1.,'half':.5}.get(v,1.)
                    a=s*h*(freq*x+y)
                    w=u[12:,1]
                    w+=z*np.clip(a*ROLL,-ROOM-min(w),ROOM-max(w))
                if v in ('center','shoulder','soft','wide','in'):
                    target={'center':0.,'shoulder':-.04,'soft':-.04,'wide':-.065,'in':.04}[v]
                    u[:4,0]-=z*SIDE*(side-target)*(.5 if v=='soft' else 1.)
                if v in ('roll','mirror'):
                    u[:4,0]+=z*(-gravity[1]+omega[0]/freq)*(.5 if v=='roll' else -.5)
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        return u

def run(job):
    label,key=job
    ApproachRest.control=label
    return dict(label=label,**inspect(key,ApproachRest))
def tricky():
    pairs=[(n,g)for n,g in CASES if g>=5]+[(150,5),(156,9),(157,12),(160,9),(163,17),(164,8),(167,5),(168,5)]
    return [('step',.9,-1.3,n,g,1,150)for n,g in pairs]
def pick(k):
    return inspect(k,ApproachRest)
if __name__=='__main__':
    if sys.argv[2].isdigit():
        ApproachRest.control=sys.argv[3]
        compare(ROOT/sys.argv[1],sys.argv[4:],int(sys.argv[2]),pick)
    else:
        names=sys.argv[2:] if sys.argv[2]!='trial' else ['yaw+'+v for v in 'center shoulder soft wide in pd velocity position negative half roll mirror'.split()]+['damp+'+v for v in 'center shoulder soft wide'.split()]
        analyze(ROOT/sys.argv[1],names,tricky(),9,run)
