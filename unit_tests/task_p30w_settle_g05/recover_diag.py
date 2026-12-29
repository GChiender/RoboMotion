"""Torsional and sagittal stabilization at onset, with no contact truth as input."""
import numpy as np,sys
from return_pose import ApproachRest,ROOT,inspect,tricky,analyze,compare,DT,MID,Q_STAND,FORE,_smooth,hip_reference,project_calf
from core_v03.controller import ROLL,SIDE
from stress_spin import ROOM
class Stabilize(ApproachRest):
    control='yaw+roll'
    pair='pole-pole'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.active and not self.ramped:
            r,p=self.pair.split('-')
            gain=1.-_smooth(self.age-1.)
            tau=np.sqrt(.447/9.81)
            def term(kind,theta,dtheta):
                if kind=='off':return 0.
                if kind=='p':return theta
                if kind=='d':return dtheta*tau
                g={'pole':1.,'half':.5,'double':2.,'minus':-1.,'tick':DT/tau}[kind]
                return theta+g*tau*dtheta
            u[:4,0]+=.5*gain*term(r,-gravity[1],omega[0])
            dw=gain*ROLL*.447/tau*term(p,gravity[0],omega[1])
            w=u[12:,1]
            w+=np.clip(dw,-ROOM-w.min(),ROOM-w.max())
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        return u

def probe(job):
    name,k=job;Stabilize.pair=name
    return dict(label=name,**inspect(k,Stabilize))
def job(k):return inspect(k,Stabilize)
if __name__=='__main__':
    if sys.argv[2]=='wide':
        Stabilize.pair=sys.argv[3]
        compare(ROOT/sys.argv[1],sys.argv[4:],9,job)
    else:
        names=sys.argv[2:] if sys.argv[2]!='mix' else 'pole-pole p-pole half-pole pole-d pole-half pole-p p-d half-d double-pole d-pole pole-double'.split()
        keys=tricky()+[('step',.9,-1.3,n,g,1,150)for n,g in ((160,12),(163,45),(150,5),(162,20),(158,12))]
        analyze(ROOT/sys.argv[1],names,keys,9,probe)
