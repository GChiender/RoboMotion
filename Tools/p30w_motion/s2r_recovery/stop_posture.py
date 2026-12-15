"""Quasi-static balance experiment. Zero-only simulator forks. Never switch into motion."""
import math
import numpy as np
from s2r_arrival import pulse

def posture(thigh=False,release=False,strong=False):
    gain,dead,cap=(1.25,.75,.06) if strong else (.7,1.5,.04)
    class Balance(pulse.controller()):
        def reset(self):
            super().reset()
            self.shift=0.

        def apply(self,cmd,q,v,mit):
            if self.sample is None:raise ValueError('missing odometry')
            if self.window is not None and np.any(cmd):raise ValueError('zero-only experiment')
            heading=self.sample[2]
            base=super().apply(cmd,q,v,mit)
            if self.window is None:return base
            turn=math.remainder(self.origin[0]-heading,math.tau)
            err=math.remainder(self.origin[1]-heading,math.tau)
            delta=max(0.,min(abs(turn),abs(err))-math.radians(dead)) if turn*err>0 else 0.
            target=math.copysign(min(cap,gain*delta),turn)
            if release and self.window>120:target=0.
            self.shift+=max(-.002,min(.002,target-self.shift))
            out=base.copy()
            out[:4,0]+=self.shift*np.array([-1.,-1.,1.,1.])
            if thigh:out[4:8,0]+=self.shift*2/3*np.array([-1.,1.,-1.,1.])
            return out
    return Balance
