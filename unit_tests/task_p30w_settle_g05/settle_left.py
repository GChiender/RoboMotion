"""Use both raw directions to check if a matching passive brake is appropriate."""
from load_transfer import *
from core_v03.controller import _smooth
from core_v03.odometry import rolling
from stress_spin import ROOM
class Arrest(ApproachRest):
    control='yaw+roll'
    brake_kind='none'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2] and mode=='walk':self.last_turn=command[2]
        self.right_only='skip' in self.brake_kind
        u=super().step(omega,gravity,q,dq,command,mode)
        if getattr(self,'last_turn',0)>MID and not any(command) and mode=='stand':
            if 'roll' in self.brake_kind:
                gain=_smooth(self.blend)
                u[:4,0]+=.5*gain*(-gravity[1]+omega[0]*np.sqrt(.447/9.81))
                u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            if 'visc' in self.brake_kind:differential(u,3.*omega[2])
            if 'coast' in self.brake_kind:
                x=rolling(omega,gravity,q,dq)
                w=u[12:,1]
                w-=np.clip(x[0]*ROLL,max(w)-ROOM,min(w)+ROOM)
            if 'force' in self.brake_kind:
                x=rolling(omega,gravity,q,dq)
                u[:4,0]-=self.blend*x[1]*DT/.447
                u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
        return u
def probe(args):
    label,k=args
    Arrest.brake_kind=label
    return dict(label=label,**inspect(k,Arrest))
def job(k):return inspect(k,Arrest)
if __name__=='__main__':
    if len(sys.argv)>2:
        Arrest.brake_kind=sys.argv[2]
        compare(ROOT/sys.argv[1],sys.argv[3:],7,job)
    else:
        keys=[('step',mu,1.3,n,g,1,150)for mu in (.9,.5)for n,g in ((161,2),(160,3),(159,2),(157,3),(150,2),(150,45))]
        analyze(ROOT/sys.argv[1],['none','skip','skip_visc','visc','roll','force','coast','roll_visc','force_visc'],keys,6,probe)
