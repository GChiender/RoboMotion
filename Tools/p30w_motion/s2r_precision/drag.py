"""Isolated simulated wheel damping when angle data cannot be used."""
import numpy as np
from s2r_drift.watch import Bounded

class Drag(Bounded):
    def reset(self):
        super().reset()
        self.slow=0

    def apply(self,cmd,q,v,mit):
        if any(x.shape!=shape or not np.isfinite(x).all() for x,shape in
               ((cmd,(3,)),(q,(4,)),(v,(4,)),(mit,(16,6)))):
            raise ValueError('invalid hold data')
        if self.mode=='base' or np.max(abs(cmd))>1.e-10 or (not self.unreliable and np.max(abs(q))<12.49):
            return super().apply(cmd,q,v,mit)
        u=mit[-4:]
        if u[:,:4].any() or not (u[:,5]==60).all() or not np.isin(u[:,4],[5,8,12]).all():
            raise ValueError('unrecognized stop')
        if not self.unreliable:
            self.reset()
            self.unreliable=True
        self.slow=min(self.slow+1,12) if max(abs(v))<=.25 else 0
        if self.slow<3:return mit
        out=mit.copy()
        out[-4:,2]=np.clip(-.6*(self.slow-2)*v,-1.2,1.2)
        return out
