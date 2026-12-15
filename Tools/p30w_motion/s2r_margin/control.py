"""Experimental zero-speed hold, simulation only. q and v are the aged four-wheel samples."""
import math
import numpy as np
from s2r_drift.watch import Bounded

MODES=('both','roll','yaw','guarded')
DIFF=np.array([-1.,1.,-1.,1.])
RADIUS=.108
SPAN=.50
DT=.020
ROLL=.006
YAW=math.radians(.6)


class Guard(Bounded):
    axes='both'

    def reset(self):
        super().reset()
        self.age=0
        self.previous=None
        self.integral=np.zeros(2)
        self.dwell=np.zeros(2,dtype=int)

    def apply(self,cmd,q,v,mit):
        if any(x.shape!=s or not np.isfinite(x).all() for x,s in
               ((cmd,(3,)),(q,(4,)),(v,(4,)),(mit,(16,6)))):
            raise ValueError('invalid hold input')
        if self.mode=='base' or np.max(abs(cmd))>1.e-10 or (not self.unreliable and np.max(abs(q))<12.49):
            return super().apply(cmd,q,v,mit)
        if not self.unreliable:
            self.reset()
            self.unreliable=True
        w=mit[-4:]
        if w[:,:4].any() or not (w[:,5]==60).all() or not np.isin(w[:,4],[5,8,12]).all():
            raise ValueError('unexpected wheel target')
        self.age+=1
        # Reject the initial braking transient. Integration is local to the current stop.
        if self.age<5:return mit
        vel=np.array([v.mean(),v@DIFF*.25])
        if self.previous is None:
            self.previous=vel
            return mit
        self.integral+=.5*DT*(vel+self.previous)
        self.previous=vel
        magnitude=abs(self.integral)*RADIUS*np.array([1.,2./SPAN])
        active=(magnitude>=[ROLL,YAW]) & [self.axes!='yaw',self.axes!='roll']
        self.dwell=np.where(active,np.minimum(self.dwell+1,10),0)
        if not self.dwell.any():return mit
        drag=-(8.*self.integral+6.*vel)*(self.dwell/10.)
        correction=np.clip(drag[0]+DIFF*drag[1],-1.2,1.2)
        out=mit.copy()
        out[-4:,2]=correction
        return out


def controller(mode):
    if mode not in MODES:raise ValueError('unknown experiment')
    return type('Stop_'+mode,(Guard,),dict(axes=mode))
