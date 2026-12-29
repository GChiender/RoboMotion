"""Separate stiffness and velocity on the remaining support diagonal."""
from load_transfer import ApproachRest,ROOT,inspect,compare,analyze,DT,MID,hip_reference,np
from core_v03.controller import _smooth
from core_v03.odometry import rolling
import sys

class RollBrake(ApproachRest):
    control='yaw+roll'
    law='servo'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2] and mode=='walk':self.last_turn=command[2]
        u=super().step(omega,gravity,q,dq,command,mode)
        if getattr(self,'last_turn',0)>MID and not any(command) and mode=='stand':
            tau=float(np.mean(u[:4,4]/u[:4,3]))
            s=np.sqrt(.447/9.81)
            lead={'servo':tau,'tick':DT,'half':s/2,'rate':s,'gravity':0.,'lag':s,'tight':s,'delay':tau,'full':s}[self.law]
            stiffness=0. if self.law=='rate' else 1.
            gain=_smooth(self.blend)
            if self.law in ('delay','lag'):gain*=1.-_smooth(abs(self.velocity[2])/self.last_turn)
            if self.law=='tight':gain*=.5
            if self.law=='full':gain*=2.
            u[:4,0]+=.5*gain*(-gravity[1]*stiffness+omega[0]*lead)
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
        return u

def probe(args):
    label,k=args
    RollBrake.law=label
    return dict(label=label,**inspect(k,RollBrake))
def judge(k):return inspect(k,RollBrake)
if __name__=='__main__':
    if len(sys.argv)>2:
        RollBrake.law=sys.argv[2]
        compare(ROOT/sys.argv[1],sys.argv[3:],8,judge)
    else:
        keys=[('step',.9,1.3,n,g,1,150)for n in range(157,164)for g in (2,3)]
        analyze(ROOT/sys.argv[1],'servo tick half rate gravity lag tight delay full'.split(),keys,6,probe)
