"""How much contact energy was present before the accepted yaw reached zero?"""
import sys,numpy as np
from standing_start import Cold,ROOT,inspect,analyze,CASES
from stress_spin import balance,differential
from core_v03.controller import SIDE,FORE,MID,TRACK,ROLL,LOW,DT,_smooth,Q_STAND
from core_v03.continuous import project_calf
from core_v03.settling import hip_reference
from core_v03.odometry import rolling

class Intermediate(Cold):
    restart='settled'
    leak='renew'
    damping='none'
    def reset(self):
        super().reset()
        self.trailing=False
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2] or mode!='walk':self.trailing=False
        elif self.velocity[2]<-2*MID:self.trailing=True
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.trailing and mode=='walk' and abs(self.velocity[2])<.9-1.e-8:
            v=self.velocity[2]
            z=1.-_smooth((abs(v)-MID)/(.9-MID))
            kind=self.damping
            if kind in ('current','fast','mild','viscous','both'):
                rate=omega[2] if kind=='viscous' else min(0.,omega[2]-v)
                differential(u,z*rate*dict(current=3.,fast=6.,mild=1.,viscous=3.,both=3.)[kind])
            if kind in ('xy','forward','both','odom','west'):
                a=dq[12:].mean()
                if kind=='odom':a=ROLL*rolling(omega,gravity,q,dq)[0]
                if kind=='west':a=-a
                u[12:,1]-=z*np.clip(a,-1.,1.)
            if kind in ('hip','in','out','torsion','pin'):
                unit=FORE if kind=='torsion' else SIDE
                err=(q[:4]-Q_STAND[:4])@unit/4
                ref={'hip':0.,'in':.04,'out':-.04,'torsion':0.,'pin':0.}[kind]
                k=1. if kind!='pin'else .5
                u[:4,0]-=z*k*unit*(err-ref)
            if kind in ('pitch','tick','level','damper','lean'):
                balance(u,omega,gravity,q,dq,'level' if kind=='lean'else kind,-z if kind=='lean'else z)
            if kind=='xy':
                u[:4,0]-=z*DT*rolling(omega,gravity,q,dq)[1]/.447
            if kind!='none':
                u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
                u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        return u

def one(job):
    label,k=job
    Intermediate.damping=label
    return dict(label=label,**inspect(k,Intermediate))
if __name__=='__main__':
    names=sys.argv[2:] or 'none mild current fast viscous xy forward both odom west hip in out pin torsion pitch tick damper level lean'.split()
    keys=[('step',.9,-1.3,n,g,1,150)for n,g in CASES if g>=5]+[('step',.9,-1.3,n,g,1,150) for n,g in ((150,5),(156,9),(157,12),(160,9),(163,17),(164,8),(167,5),(168,5))]
    analyze(ROOT/sys.argv[1],names,keys,9,one)
