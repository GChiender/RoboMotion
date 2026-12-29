"""Check margin of the delayed hips during a resumed, unreset clock."""
from gyro_handover import SenseSwitch,carry
from return_pose import ROOT,inspect,analyze,compare,np,DT,MID,hip_reference,_smooth
from measure import warm,sim
import sys
from core_v03.controller import LOW
class Bound(SenseSwitch):
    treatment='active'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if self.gap and command[2]<-MID:
            self.in_overlap=2*MID<-self.velocity[2]<2*MID+LOW-1.e-9
        u=super().step(omega,gravity,q,dq,command,mode)
        test=self.treatment
        if getattr(self,'in_overlap',False):
            if test=='full' or test=='active' and self.motion_ticks or test=='trailing' and self.stand_brake:
                u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            if test=='rear' and self.motion_ticks:u[2:4,0]=hip_reference(u[2:4],q[2:4],dq[2:4])
        return u

def one(job):
    name,key=job;Bound.treatment=name
    return dict(label=name,**inspect(key,Bound))

def trace():
    w=warm(.5,[-1.3]*169+[0.]*5,SenseSwitch)
    print('enter',w.gyro,carry(-w.controller.velocity[2],w.gyro))
    rec=sim.Recorder(w,225)
    for t in range(225):
        rec.tick(-1.3 if t<150 else 0.,t>=150)
        if rec.data[-1][-1].any():
            print(t,w.controller.motion_ticks,w.controller.active,w.controller.stand_brake,w.controller.age,rec.data[-1][-1])
if __name__=='__main__':
    trace()
    keys=[('step',mu,-1.3,n,5,1,150)for mu in (.5,.9,.7)for n in range(150,174)]
    analyze(ROOT/sys.argv[1],sys.argv[2:]or ['active','full','rear'],keys,9,one)
