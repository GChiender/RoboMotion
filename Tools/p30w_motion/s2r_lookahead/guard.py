"""Additional conservative veto on returned simulation proposals. No transport."""
import math
class Stop:
    def __init__(self):
        self.last=None
        self.state='approach'
        self.began=self.since=self.end=None
    def sample(self,t,h,still,valid,fresh,resumed):
        if (self.state=='review' or type(t)!=int or t<0 or t%20 or
            (self.last!=None and not 0<t-self.last<=200) or
            type(h) not in (int,float) or not math.isfinite(h) or
            any(type(x)!=bool for x in (still,valid,fresh,resumed))):
            self.state='review'
            return False
        self.last=t
        if self.state=='pass':return True
        if self.state=='approach':
            if abs(h)<1.05:return True
            self.state='wait'
            self.began=t
        if not (still and valid and fresh):
            self.since=None
            return False
        if self.since is None:self.since=t
        # A genuine recovery also requires the original graph's relocalization and clear clock.
        if t-self.since<3000 and not resumed:return False
        self.state='pass';self.end=t
        return True
