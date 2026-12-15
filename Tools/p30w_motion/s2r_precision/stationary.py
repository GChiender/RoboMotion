"""Simulation veto only. Identical translations do not prove a sensor has stopped."""
import math
from contextlib import contextmanager
from unittest.mock import patch
from s2r_drift import watch

class Repeated:
    def __init__(self):
        self.last=self.xy=self.fault=None
        self.count=0

    def step(self,t,xy):
        if self.fault:return self.fault
        if (type(t) is not int or not isinstance(xy,(tuple,list)) or len(xy)!=2
                or not all(type(v) in (int,float) and math.isfinite(v) for v in xy)
                or (self.last is not None and t<=self.last)):
            self.fault='bad_xy'
        else:
            point=tuple(xy)
            self.count=self.count+1 if self.last==t-100 and self.xy==point else 1
            self.xy,self.last=point,t
            if self.count>=5:self.fault='constant_xy'
        return self.fault

@contextmanager
def veto():
    previous=watch.observe
    def observe(t,gate,frame,prior):
        stamp,digest,r=previous(t,gate,frame,prior)
        return stamp,digest,dict(r,raw_xy=tuple(float(x) for x in prior[:2]))
    class Cautious(watch.Watch):
        def __init__(self):
            super().__init__()
            self.repeat=Repeated()
        def update(self,t,zero,pair=None):
            cause=super().update(t,zero,pair)
            if cause:return cause
            if not zero:self.repeat=Repeated()
            elif pair is not None:self.fault=self.repeat.step(t,pair[2].get('raw_xy'))
            return self.fault
    with patch.multiple(watch,Watch=Cautious,observe=observe):yield
