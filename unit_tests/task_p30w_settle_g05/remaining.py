"""Support when the request rebounds faster than half a yaw ramp."""
import sys,numpy as np
from return_pose import ApproachRest,inspect,ROOT,analyze,compare,MID,DT,project_calf,hip_reference,_smooth
from recover_diag import Stabilize
from core_v03.controller import YAW_CAP,ROLL
from stress_spin import ROOM
class Entry(Stabilize):
    test='hip'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2]<-MID and self.gap and self.previous_request<-MID and mode=='walk':
            speed=-self.velocity[2]
            self.fast_gate=speed>2*MID
            self.pair='p-pole' if speed<1e-8 else 'pole-pole' if speed<=MID else 'off-pole'
        if getattr(self,'fast_gate',False) and command[2]<-MID and mode=='walk':
            u=ApproachRest.step(self,omega,gravity,q,dq,command,mode)
            if self.active and not self.ramped:
                t=self.test
                gain=1.-_smooth(self.age-1.)
                if t.startswith('hip'):u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
                if 'pitch' in t:u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
                if 'thigh' in t:u[4:8,0]=project_calf(u[4:8],q[4:8],dq[4:8])
                if 'rl' in t:u[2,0]=hip_reference(u[2:3],q[2:3],dq[2:3])[0]
                if 'rear' in t:u[2:4,0]=hip_reference(u[2:4],q[2:4],dq[2:4])
                if 'rat' in t or 'vel' in t or 'sag' in t or 'pd' in t or 'pos' in t:
                    scale=.5 if 'sag'in t else 1.
                    lead=0. if 'pos'in t else 2. if 'rat'in t else 1.
                    rate=(0. if 'vel'in t else np.sqrt(.447*9.81)*gravity[0])+.447*lead*omega[1]
                    w=u[12:,1];w+=np.clip(gain*ROLL*rate*scale,-ROOM-w.min(),ROOM-w.max())
            return u
        return super().step(omega,gravity,q,dq,command,mode)
def probe(job):
    label,k=job;Entry.test=label
    return dict(label=label,**inspect(k,Entry))
def one(k):return inspect(k,Entry)

if __name__=='__main__':
    if sys.argv[2]=='wide':
        Entry.test=sys.argv[3]
        compare(ROOT/sys.argv[1],sys.argv[4:],9,one)
    else:
        keys=[('step',.9,-1.3,n,5,1,150)for n in range(150,174)]
        names=sys.argv[2:]if sys.argv[2]!='test'else 'hip hip_thigh rl_thigh rear_thigh hip_pitch_vel hip_pitch_rat hip_pitch_sag hip_thigh_pd hip_pd hip_vel'.split()
        analyze(ROOT/sys.argv[1],names,keys,6,probe)
