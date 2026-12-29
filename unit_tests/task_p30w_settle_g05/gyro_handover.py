"""In the overlap band, keep the moving clock only with observed angular margin."""
from fast_switch import Switch,inspect,ROOT,compare,MID,np
from recover_diag import Stabilize
from core_v03.controller import LOW,_smooth
from core_v03.settling import hip_reference
import sys

def carry(speed,gyro):
    if speed>=2*MID+LOW-1.e-9:return True
    return speed>2*MID and -gyro[2]-speed>np.linalg.norm(gyro[:2])

class SenseSwitch(Switch):
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2] and mode=='walk':self.last_turn=command[2]
        if command[2]<-MID and self.gap:
            self.switch='bridge'if carry(-self.velocity[2],omega)else 'pitch'
        u=super().step(omega,gravity,q,dq,command,mode)
        if getattr(self,'last_turn',0)>MID and not any(command)and mode=='stand':
            u[:4,0]+=.5*_smooth(self.blend)*omega[0]*np.sqrt(.447/9.81)
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
        return u

def job(k):return inspect(k,SenseSwitch)
if __name__=='__main__':
    if sys.argv[2]=='test':
        from balance_cold import analyze
        def probe(x):return dict(label=x[0],**job(x[1]))
        keys=[('step',mu,-1.3,n,5,1,150)for mu in (.9,.7,.5) for n in range(150,174)]
        analyze(ROOT/sys.argv[1],['gyro'],keys,8,probe)
    else:compare(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]),job)
