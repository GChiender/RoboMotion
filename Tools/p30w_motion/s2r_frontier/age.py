"""Causal pose buffer for the simulated straight hold only."""
from collections import deque
from s2r_margin.common import Straight

def delayed(ms,aligned):
    if type(ms) is not int or ms not in (0,40,100,200) or type(aligned) is not bool:
        raise ValueError('unregistered clock')
    lag=ms//20
    class Timed(Straight):
        def __init__(self,mode):
            super().__init__(mode)
            self.xy=deque(maxlen=lag+1)

        def observe(self,x,y,h,target,theta):
            super().observe(x,y,h,target,theta)
            self.xy.append((x,y))

        def apply(self,cmd,q,v,mit):
            if self.sample is None:raise ValueError('pose not received')
            # Incoming target, orientation and joint clock are unchanged. Only XY is delayed.
            x,y=self.xy[0]
            self.sample=(x,y,*self.sample[2:])
            # count is how many clipped ticks elapsed BEFORE this invocation.
            # The first lag ticks cannot supply an anchor acquired during this stop.
            # Keep their displacement identically zero and latch the first valid XY
            # on tick lag. Wheel-speed integration still runs on every clipped tick.
            if aligned and self.stop is not None and self.count<=lag:
                self.stop=(x,y,*self.stop[2:])
            return super().apply(cmd,q,v,mit)
    return Timed
