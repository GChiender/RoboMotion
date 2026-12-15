"""A simulator-only hold experiment. Inputs are the aged wheel readings, never truth."""
import numpy as np

MODES=('base','lock','ramp')


class Brake:
    def __init__(self,mode):
        if mode not in MODES:
            raise ValueError('unknown hold')
        self.mode=mode
        self.reset()

    def reset(self):
        self.anchor=None
        self.quiet=0
        self.progress=0

    def apply(self,cmd,q,v,mit):
        if any(x.shape!=shape or not np.isfinite(x).all()
               for x,shape in ((cmd,(3,)),(q,(4,)),(v,(4,)),(mit,(16,6)))):
            raise ValueError('invalid simulated input')
        if self.mode=='base':
            return mit
        if np.max(np.abs(cmd))>1.e-10:
            self.reset()
            return mit
        w=mit[-4:]
        if w[:,:4].any() or not (w[:,5]==60).all() or w[:,4].min()!=w[:,4].max() or w[0,4] not in (5,8,12):
            raise ValueError('unexpected reference hold')
        if self.anchor is None:
            self.quiet=self.quiet+1 if np.max(np.abs(v))<=.15 else 0
            if self.mode=='ramp' and self.quiet<5:
                return mit
            self.anchor=q.copy()
        self.progress=10 if self.mode=='lock' else min(10,self.progress+1)
        a=self.progress/10
        out=mit.copy()
        out[-4:,0]=self.anchor
        out[-4:,3]=8*a
        out[-4:,4]=(1-a)*w[0,4]+5*a
        return out
