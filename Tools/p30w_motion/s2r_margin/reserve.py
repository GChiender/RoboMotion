"""Wheel-only simulation candidate. Estimates arrive once per controller tick."""
import math
import numpy as np
from s2r_drift.watch import Bounded

class Reserve(Bounded):
    sample=None

    def reset(self):
        super().reset()
        self.stop=None
        self.count=0
        self.spin=self.drift=False
        self.effort=np.zeros(4)
        self.last_speed=self.offset=0.

    def observe(self,x,y,h,target,theta):
        if self.sample is not None or len(target)!=2 or not np.isfinite([x,y,h,*target,theta]).all():
            raise ValueError('invalid pose')
        self.sample=x,y,h,target,theta

    def apply(self,cmd,q,v,mit):
        if self.sample is None:raise ValueError('missing pose')
        x,y,h,target,theta=self.sample
        self.sample=None
        if any(x.shape!=s or not np.isfinite(x).all() for x,s in
               ((cmd,(3,)),(q,(4,)),(v,(4,)),(mit,(16,6)))):
            raise ValueError('input')
        if self.mode=='base' or np.max(abs(cmd))>1.e-10 or (not self.unreliable and np.max(abs(q))<12.49):
            return super().apply(cmd,q,v,mit)
        if not self.unreliable:
            self.reset()
            self.unreliable=True
        w=mit[-4:]
        if w[:,:4].any() or not (w[:,5]==60).all() or not np.isin(w[:,4],[5,8,12]).all():
            raise ValueError('unexpected wheel target')
        if self.stop is None:
            err=math.remainder(theta-h,math.tau)
            self.stop=x,y,theta,math.dist((x,y),target)<=.07 and abs(err)<=math.radians(3)
        x0,y0,heading,eligible=self.stop
        self.count+=1
        speed=v.mean()
        if self.count>5:self.offset+=.01*(speed+self.last_speed)
        self.last_speed=speed
        # Keep the reference from initial zero. A goal change during a pause cannot redirect this hold.
        angle=math.remainder(heading-h,math.tau)
        self.spin|=eligible and abs(angle)>math.radians(4.1)
        self.drift|=math.hypot(x-x0,y-y0)>.035
        if not (self.spin or self.drift):return mit
        spin=math.copysign(max(0.,abs(angle)-math.radians(3))*32,angle) if self.spin else 0.
        common=-8.*self.offset-6.*speed if self.drift else 0.
        target_nm=common+np.array([-1.,1.,-1.,1.])*spin
        self.effort+=np.clip(np.clip(target_nm,-1.2,1.2)-self.effort,-.12,.12)
        out=mit.copy();out[-4:,2]=self.effort
        return out
