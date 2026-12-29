"""Test whether strong post-release damping merely transfers the load to the thighs."""
import sys,numpy as np
from coast import Absorb
from carry import ROOT,study,straight
from core_v03.continuous import project_calf
from core_v03.settling import hip_reference
from core_v03.controller import DT
from settle import ROOM

class Guarded(Absorb):
    projection_kind='block'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.coasting:
            if self.projection_kind in ('block','thigh','all'):
                k=slice(4,8 if self.projection_kind=='thigh' else 12)
                u[k,0]=project_calf(u[k],q[k],dq[k])
                if self.projection_kind=='all':u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            if self.projection_kind in ('offset','age','ahead'):
                leg=u[4:12]
                sp=dq[4:12]
                goal,v,ff,kp,kd,cap=leg.T
                age=.002 if self.projection_kind=='age' else DT/2 if self.projection_kind=='ahead' else DT
                now=q[4:12]+sp*.002-(ff+kd*(v-sp))/kp
                radius=cap/kp*(DT/(DT+age))
                leg[:,0]=np.clip(goal,now-radius,now+radius)
        return u

def one(args):
    label,k=args
    Guarded.projection_kind,s,Guarded.law=label.split('_')
    Guarded.gain=float(s)
    try:return dict(name=label,status='ok',**straight(k,Guarded))
    except (ValueError,AssertionError,KeyError) as e:
        sh,mu,r,n,g,s,m=k
        return dict(name=label,status=repr(e),shape=sh,mu=mu,r=r,n=n,pause=g,m=m)
if __name__=='__main__':
    labels=sys.argv[2:]or [a+'_'+str(b)+'_'+c for a in ('block','thigh','age','ahead','offset')for b in (3,6) for c in ('coastpi','coastgait')]
    keys=[('step',.9,-1.3,n,g,1,150)for n,g in ((150,2),(155,2),(162,2),(168,2),(171,2),(150,1),(150,3),(170,3),(171,4))]
    study(ROOT/sys.argv[1],labels,keys,one)
