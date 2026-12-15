"""An extra offline execution veto. No graph mutation or access to simulation state."""
from math import dist, isfinite, pi, remainder


class Gate:
    def __init__(self,home=(1.,4.)):
        self.home=tuple(home)
        self.arrival=self.since=self.release=self.new_image=None
        self.phase='locate'
        self.last=-20
        self.image=-1

    def sample(self,t,*,xy,yaw,still,healthy,range_ms,age_ms,serial,free,blocked,ok):
        if self.phase=='review':
            return False
        if not (type(t) is int and t==self.last+20 and healthy is True
                and type(range_ms) is int and 0<=t-range_ms<=100
                and type(serial) is int and serial>=0 and serial>=self.image
                and type(age_ms) in (float,int) and 0<=age_ms<=230
                and isinstance(xy,(list,tuple)) and len(xy)==2 and
                all(type(x) in (float,int) and isfinite(x) for x in (*xy,yaw))
                and all(type(x) is bool for x in (still,free,blocked,ok))):
            self.phase='review'
            return False
        self.last=t
        if serial!=self.image:
            self.new_image=t
            self.image=serial
        if t-self.new_image>230:
            self.phase='review'
            return False
        if self.release is None:
            if not still or dist(self.home,xy)>.08 or abs(remainder(yaw,2*pi))>pi/36:
                self.arrival=self.since=None
                self.phase='locate'
                return False
            if self.arrival is None:
                self.arrival=t
            self.phase='observe'
            if not free:
                self.since=None
            elif self.since is None:
                self.since=t
            if (t%200 or self.since is None or t-self.since<2000 or
                    t-self.arrival<3000 or blocked or not ok):
                return False
            self.release=t
            self.phase='pass'
        # The normal interlock still owns recovery and revocation once handed off.
        return ok and free
