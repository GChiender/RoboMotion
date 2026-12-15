"""Activation by an observed standstill, cleared only by a new motion command."""
from .imu import Motion
import math


class Track(Motion):
    def __init__(self):
        super().__init__()
        self.idle=[]
        self.count=0
        self.offset=None
        self.watching=False

    def step(self,t,active,x,zero):
        if self.fault:return self.fault
        if t<0:
            cause=super().tick(t,False,x)
            if not cause and -1000<=t and zero:
                self.idle.append(tuple(x))
                self.count+=int(active)
            return cause
        if self.offset is None:
            if t==0 and len(self.idle)==50 and self.count>=20:
                self.offset=[math.fsum(a)/50 for a in zip(*self.idle)]
            if self.offset is None or math.hypot(*self.offset)>.1:
                self.fault='imu_unready'
                return self.fault
        self.watching=bool(zero and (active or self.watching))
        return super().tick(t,self.watching,[v-b for v,b in zip(x,self.offset,strict=True)])
