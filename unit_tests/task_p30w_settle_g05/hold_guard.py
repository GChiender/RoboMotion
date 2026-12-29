"""Check the whole hold, independent of whether the current request is decreasing."""
from time_band import ROOT,run,trial,Profile,Plan
from core_v03.settling import hip_reference
import sys
class Guard(Profile):
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
        return u

def one(job):
    g,k=job
    return dict(group=g,**trial(k,Guard))
if __name__=='__main__':
    run(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]),one)
