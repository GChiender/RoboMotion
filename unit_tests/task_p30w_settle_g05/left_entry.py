"""Probe interruption of the left stepping reference when braking lags the physical state."""
import sys
import numpy as np
from left_recovery import Recovery, problems, inspect, ROOT, LIVE, MID, TURNS, YAW_CAP, study, DT, _smooth
from bilateral import grid_for,grid
from core_v03.controller import TRACK, ROLL, SIDE, Q_STAND
from pressure import differential, H, yaw_rate, DELAY, brake_arc

class ArcEntry(Recovery):
    start='clock'
    trigger='transit'
    features=('roll',)
    def reset(self):
        super().reset()
        self.changed=False
        self.area=0.
        self.prev_speed=0.
        self.prev_feedback=None
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        entry=self.gap and mode=='walk' and z>MID and self.previous_request>MID
        if not z or mode!='walk':
            self.changed=False
            self.prev_feedback=None
            self.area=0.
        if entry:
            v=self.velocity[2]
            eligible=v<LIVE-1e-8 and (v>1e-8 or self.trigger=='slow')
            self.changed=eligible
            if eligible:
                if self.start in ('clock','reset','phase','slow','power','damping'):
                    self._clock_reset()
                if self.start in ('reset','phase','slow','power'):
                    self._forget()
                    self.integral=self.anchor=0.
                    self.scale=1.
                if self.start in ('phase','slow','power'):
                    self.blend=0.
                if self.start=='damping':
                    self.blend=0.
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.returned and 'area' in self.features:
            a=self.since*DT*TURNS[1][0]
            rate=yaw_rate(omega,gravity)
            if self.prev_feedback is not None:
                self.area+=DT*(self.prev_speed-.5*(self.prev_feedback+rate))-DELAY*(rate-self.prev_feedback)
            self.prev_speed=z
            self.prev_feedback=rate
            differential(u,-1.8*_smooth(a-1.)*(self.area-brake_arc(self.velocity[2])))
        return u
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        previous=self.previous_pitch.copy()
        if self.changed and self.start=='slow':
            self.restarting=True
            self.surge=1.
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.changed and self.start in ('power','smooth'):
            weight=.5*(1.-_smooth(DT*self.since*TURNS[1][0]-1.))
            u[4:12,0]+=weight*(previous-u[4:12,0])
        return u

def cls(name):
    trigger,start,*features=name.split('+')
    return type('Reentry',(ArcEntry,),dict(trigger=trigger,start=start,features=features))
def one(job):
    label,k=job
    return dict(label=label,**inspect(k,cls(label)))

def sets(g):
    if g=='variants':
        return [f'transit+{a}+{f}'for a in ['clock','reset','phase','slow','power','smooth','damping']for f in ['roll','pitch+pose','prebrake','pitch+roll+clear']], [*problems()[:2],problems()[3],*problems()[6:11]]
    if g=='bands':
        return [f'slow+{a}+{f}'for a in ['clock','reset','phase','slow','power','damping']for f in ['roll','pitch+pose','prebrake','pitch+roll+clear']],problems()
    if g=='hottest':
        return [('step',.9,1.3,n,g,1,150)for n in [150,154,161,168,173,181,193,201]for g in (5,6,7,8,9,10,11,12,13,14,15,17,27,45)]
    return grid_for(g)

if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    n=int(sys.argv[2])
    if sys.argv[3] in ('variants','bands'):
        study(dest,*sets(sys.argv[3]),n,func=one)
    elif sys.argv[3]=='study':
        study(dest,sys.argv[5:],sets(sys.argv[4]),n,func=one)
    else:
        grid.inputs=sets
        grid.RawTurn=cls(sys.argv[3])
        grid.run(dest,sys.argv[4:],n)
