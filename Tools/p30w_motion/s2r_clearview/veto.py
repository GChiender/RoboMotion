"""Additional offline veto, never a motion proposal. Only consumes received observations."""
from math import isfinite,remainder,tau

class Observe:
    def __init__(self):
        self.stage='initial'
        self.previous=self.origin=self.since=None

    def step(self,t,yaw,still,free,fresh,recovered):
        if (self.stage=='review' or type(t)!=int or t<0 or t%20 or
            (t!=0 if self.previous is None else not 0<t-self.previous<=200) or
            type(yaw) not in (int,float) or not isfinite(yaw) or
            any(type(x)!=bool for x in (still,free,fresh,recovered)) or not fresh):
            self.stage='review'
            return False
        self.previous=t
        if self.origin is None:self.origin=yaw
        if self.stage=='released':return True
        if self.stage=='initial':
            if abs(remainder(yaw-self.origin,tau))<.05:return True
            self.stage='observe'
        if not (still and free):
            self.since=None
            return False
        if self.since is None:self.since=t
        if not recovered and t-self.since<3000:return False
        self.stage='released'
        return True
