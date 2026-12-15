"""Short-window velocity change. Never estimates absolute velocity or grants motion."""
from collections import deque
import math


class Motion:
    def __init__(self):
        self.fault=self.last=None
        self.acc=deque(maxlen=20)
        self.speed=None

    def tick(self,t,active,x):
        if not self.fault:
            if type(t) is not int or self.last is not None and t-self.last!=20:self.fault='imu_gap'
            elif x is None or len(x)!=2 or not all(math.isfinite(v) for v in x):self.fault='imu_invalid'
            elif not active:
                self.acc.clear()
                self.speed=None
            else:
                self.acc.append(tuple(x))
                if len(self.acc)==20:
                    self.speed=.02*math.hypot(*(math.fsum(v) for v in zip(*self.acc)))
                    if self.speed>.020:self.fault='inertial_motion'
        self.last=t
        return self.fault
