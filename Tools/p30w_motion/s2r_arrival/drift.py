"""Zero-command differential hold in offline simulations. No position truth."""
import math
import numpy as np
from s2r_frontier.age import delayed

def controller(k=32,dead=0,threshold=4.1,min_turn=3):
    if (threshold,min_turn) not in ((4.1,3),(3.5,2),(3,2)):raise ValueError('timing')
    if k not in (32,64) or dead not in (0,2):raise ValueError('trial')
    class AntiSpin(delayed(100,True)):
        def reset(self):
            super().reset()
            self.first=None
            self.working=False
            self.actual=np.zeros(4)

        def apply(self,cmd,q,v,mit):
            if self.sample is None:raise ValueError('pose')
            h,goal=self.sample[2],self.sample[4]
            out=super().apply(cmd,q,v,mit)
            if self.stop is None:return out
            if self.first is None:self.first=h,goal
            start,target=self.first
            error=math.remainder(target-h,math.tau)
            turn=math.remainder(start-h,math.tau)
            near=abs(math.remainder(target-start,math.tau))<=math.radians(3.)
            self.working |= near and error*turn>0 and (
                abs(turn)>math.radians(3.5) or (abs(turn)>=math.radians(min_turn) and abs(error)>math.radians(threshold)))
            if not self.working:
                self.actual=out[-4:,2].copy()
                return out
            # Differential effort only to resist departure from both references.
            angle=min(abs(error),max(0.,abs(turn)-math.radians(dead))) if error*turn>0 else 0.
            differential=math.copysign(k*angle,turn)
            effort=out[-4:,2]+differential*np.array([-1.,1.,-1.,1.])
            self.actual+=np.clip(np.clip(effort,-1.2,1.2)-self.actual,-.12,.12)
            new=out.copy()
            new[-4:,2]=self.actual
            return new
    return AntiSpin
