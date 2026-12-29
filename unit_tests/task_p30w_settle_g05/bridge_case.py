"""Smooth-out catch feedback as the observed velocity returns to the free-running band."""
import sys,numpy as np
from converge import Converge
from return_pose import inspect,ROOT,analyze,DT,MID,hip_reference,project_calf,_smooth
from core_v03.controller import TURNS,LOW,ROLL
from stress_spin import ROOM
class Catch(Converge):
    feedback='damp'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2]<-MID and self.gap and self.previous_request<-MID and mode=='walk':
            self.support_gain=1.-_smooth((-self.velocity[2]-2*MID)/LOW)
        g=getattr(self,'support_gain',0.)
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.motion_ticks and command[2]<-MID and g>0.:
            # Fade away at the end of the next step cycle.
            t=(self.motion_ticks-2)*DT*TURNS[-1][0]
            s=g*(1.-_smooth(t))
            if self.feedback.startswith('brief'):s=g*(1.-_smooth(2*t))
            if self.feedback.startswith('steady'):s=g*(1.-_smooth(t-1.))
            kind=self.feedback.split('_')[-1]
            tau=np.sqrt(.447/9.81)
            if kind in ('damp','hip','pd','rate','roll','tilt'):
                a=0. if kind in ('damp','rate')else -gravity[1]
                da=0. if kind=='tilt'else omega[0]*tau
                u[:4,0]+=s*.5*(a+da)
            if kind in ('damp','pitch','pd','rate','wheel','tilt','both','yaw'):
                phi=0. if kind in ('rate','wheel')else gravity[0]
                v=0. if kind=='tilt' else tau*omega[1]
                w=u[12:,1]
                w+=np.clip(s*ROLL*.447/tau*(phi+v),-ROOM-w.min(),ROOM-w.max())
            if kind in ('both','yaw'):
                from stress_spin import differential
                differential(u,s*3.*(omega[2]-self.velocity[2]))
        return u
def one(job):
    name,k=job;Catch.feedback=name
    return dict(label=name,**inspect(k,Catch))
if __name__=='__main__':
    keys=[('step',.9,-1.3,n,5,1,150)for n in range(150,174)]
    names=sys.argv[2:]or 'pitch pd wheel rate tilt hip damp yaw brief_pitch brief_pd steady_pitch steady_pd'.split()
    analyze(ROOT/sys.argv[1],names,keys,7,one)
