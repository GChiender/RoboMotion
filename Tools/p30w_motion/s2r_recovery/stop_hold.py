"""One finite anticipatory correction in the clipped-wheel offline simulation."""
import math
import numpy as np
from s2r_arrival import pulse

def imminent(start,goal,h,old):
    """Only initial and current heading, initial target, and heading 100 ms ago."""
    turn=math.remainder(start-h,math.tau)
    err=math.remainder(goal-h,math.tau)
    speed=math.remainder(old-h,math.tau)/.1
    return (abs(math.remainder(goal-start, math.tau))<=math.radians(3)
            and turn*speed>0 and err*turn>0 and abs(speed)>.05 and abs(turn)>=math.radians(.5)
            and abs(turn)+.30*abs(speed)>math.radians(3.5))

def controller():
    class Early(pulse.controller()):
        def apply(self,cmd,q,v,mit):
            if self.sample is None:raise ValueError('missing odometry')
            if (self.origin is not None and self.window is None and len(self.history)>=5
                and np.max(np.abs(cmd))<=1.e-10 and imminent(*self.origin,self.sample[2],self.history[-5])):
                self.window=0
            return super().apply(cmd,q,v,mit)
    return Early
