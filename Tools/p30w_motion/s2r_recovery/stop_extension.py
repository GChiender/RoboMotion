"""Quasi-static balance experiment. Zero-only simulator forks. Never switch into motion."""
import math
import numpy as np
from s2r_arrival import pulse

from pathlib import Path
from unittest.mock import patch
import sys
from . import stop_fork as fk
from .stop_fork import m

def widened():
    gain,dead,cap=1.7,.75,.085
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
            self.shift+=max(-.002,min(.002,target-self.shift))
            out=base.copy()
            out[:4,0]+=self.shift*np.array([-1.,-1.,1.,1.])
            return out
    return Balance

def run(src,root):
    dest=root/'延长'
    with patch.object(fk,'FINAL',{'pulse':pulse.controller,'support':widened}):
        fk.run(src,dest,'long')
    m.write(dest/'版本.json',dict(code=m.sha(Path(__file__)),plan=m.sha(fk.ROOT/'正式/延长设计.md')))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
