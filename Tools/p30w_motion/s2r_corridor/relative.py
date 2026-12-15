"""Simulation-only ablation on the velocity readings available during a clipped stop."""
import numpy as np
from s2r_drift.watch import Bounded


class Relative(Bounded):
    def reset(self):
        super().reset()
        self.sample=None
        self.offset=np.zeros(4)
        self.frames=0

    def apply(self,cmd,q,v,mit):
        if any(x.shape!=shape or not np.isfinite(x).all() for x,shape in
               ((cmd,(3,)),(q,(4,)),(v,(4,)),(mit,(16,6)))):
            raise ValueError('invalid hold sample')
        if np.max(abs(cmd))>1.e-10 or (not self.unreliable and np.max(abs(q))<12.49):
            return super().apply(cmd,q,v,mit)
        if not self.unreliable:
            self.reset()
            self.unreliable=True
        u=mit[-4:]
        if u[:,:4].any() or not (u[:,5]==60).all() or not np.isin(u[:,4],[5,8,12]).all():
            raise ValueError('unrecognized stop')
        speed=np.where(np.abs(v)<=.002,0.,v)
        if self.sample is None:
            self.quiet=self.quiet+1 if np.max(abs(v))<=.15 else 0
            if self.quiet==5:self.sample=speed
            return mit
        self.offset=np.clip(self.offset+.01*(self.sample+speed),-.15,.15)
        self.frames+=1
        self.sample=speed
        out=mit.copy()
        out[-4:,2]=-8*min(1.,self.frames/10)*self.offset
        return out
